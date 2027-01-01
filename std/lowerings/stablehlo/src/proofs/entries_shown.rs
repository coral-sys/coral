//! **What a port shows of the entries of a request's closed blocks** (`lemma_entries_listed`):
//! DeepSeek-V4's attention reads, for a row, one entry for each block that is closed at it, from
//! the request's first one on. A word of the launch says for each row how many these are, and the
//! request's list names their pages.
//!
//! An entry's numbers are told in runs, each a port of its own: codes and scales in one array, the
//! turned numbers in another, which may have more than one entry in a line. Where a run stands is
//! `EntryRun::place`, and nothing else in this file or in [`super::pages_shown`] says it.
//!
//! What the program has is `super::first_entries::entries_of`, its numbers cut out and read as the
//! run's.
#[cfg(verus_keep_ghost)]
use crate::checked::read_lines::run_of_lines;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::element_bytes, num::*, ops::*, RunStart};
use crate::proofs::array_places::ArrayIn;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_as_float, lemma_index_of, numbers_of, number_in},
    compose::*,
    first_entries::*,
    last_rows::{in_line, lemma_line_inside},
    lists::*,
    pages_shown::*,
    paged_port::{lemma_flat_small, word_of, RequestOf},
    rows::ListMeaning,
};
use coral_spec::execution::memory::Linear;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{eval_linear, Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the contract reads
/// The tables by which a row reads entries.
pub ghost struct EntryTables {
    /// `[requests, listed]`: the pages of each request's entries.
    pub table: ArrayIn,
    /// `[requests + 1]`: the first row of each request, and behind the last one's the number of
    /// rows.
    pub starts: ArrayIn,
    /// One word a row: how many blocks are closed at it.
    pub closed: ArrayIn,
    /// The live rows of a call, a term over its numbers.
    pub rows: Linear,
    /// The live requests of a call, a term over its numbers.
    pub served: Linear,
    /// Requests that the tables have.
    pub requests: int,
    /// Pages that a list has.
    pub listed: int,
    /// Pages of the pool.
    pub pages: int,
    /// Entries of a page.
    pub page: int,
}

/// A run of numbers in every entry of an array.
pub ghost struct EntryRun {
    /// The array; its elements are integers.
    pub array: ArrayIn,
    /// The format of the numbers whose bits they are.
    pub of: Element,
    /// Numbers of an entry in this array.
    pub wide: int,
    /// The first of the run.
    pub first: int,
    /// How many it has.
    pub many: nat,
}

impl EntryRun {
    /// **The layout**: which number of the array is number `e` of the run in entry `line`, the
    /// entries of all pages one behind the other.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn place(self, line: int, e: int) -> int {
        line * self.wide + (self.first + e)
    }
}

impl EntryTables {
    /// The page that has entry `k` of request `r`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn page_of(self, m: Mem, args: Args, r: int, k: int) -> int {
        word_of(self.table, m, args, r * self.listed + k / self.page)
    }

    /// **The tables of a launch are whole and in order**: memory has each of their words that a
    /// live row or request needs, no request begins after the next one, a live request's list names
    /// pages of the pool, and each row of a live request has a number of closed blocks that the
    /// list has room for.
    #[verifier::opaque]
    pub open spec fn sound(self, m: Mem, args: Args) -> bool {
        &&& args.base.contains_key(self.starts.buffer) && args.base.contains_key(self.table.buffer)
        &&& forall|n: int|
            0 <= n <= self.requests ==> (#[trigger] element_bytes(
                m,
                self.starts.begins(args),
                self.starts.element,
                n,
            )) is Some
        &&& forall|r: int|
            0 <= r < self.requests ==> #[trigger] word_of(self.starts, m, args, r) <= word_of(
                self.starts,
                m,
                args,
                r + 1,
            )
        &&& forall|r: int, p: int|
            self.is_live(args, r) && 0 <= p < self.listed ==> #[trigger] self.names_page(
                m,
                args,
                r,
                p,
            )
        &&& forall|i: int, r: int| #[trigger]
            self.has_row(m, args, i, r) ==> {
                &&& args.base.contains_key(self.closed.buffer)
                &&& element_bytes(m, self.closed.begins(args), self.closed.element, i) is Some
                &&& 0 <= word_of(self.closed, m, args, i) <= self.listed * self.page
            }
    }

    /// Request `r` is a live one.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn is_live(self, args: Args, r: int) -> bool {
        eval_linear(args, Seq::empty(), self.served) matches Some(n) && 0 <= r < n && n
            <= self.requests
    }

    /// Word `p` of the list of request `r` is there, and it is a page of the pool.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn names_page(self, m: Mem, args: Args, r: int, p: int) -> bool {
        let n = r * self.listed + p;
        &&& element_bytes(m, self.table.begins(args), self.table.element, n) is Some
        &&& 0 <= word_of(self.table, m, args, n) < self.pages
    }

    /// Row `i` is a live one, and of the live request `r`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn has_row(self, m: Mem, args: Args, i: int, r: int) -> bool {
        &&& eval_linear(args, Seq::empty(), self.rows) matches Some(n) && 0 <= i < n
        &&& self.is_live(args, r)
        &&& word_of(self.starts, m, args, r) <= i < word_of(self.starts, m, args, r + 1)
    }

    /// The run `x` of the entries, as a port shows it whose codec is `codec`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn shown(self, x: EntryRun, codec: CodecId) -> PagesShown {
        PagesShown {
            buffer: x.array.buffer,
            start: x.array.start,
            width: width(x.of),
            codec,
            rows: self.rows,
            served: self.served,
            requests: self.requests,
            first: |m: Mem, args: Args, r: int| word_of(self.starts, m, args, r),
            from: |m: Mem, args: Args, i: int, r: int| 0,
            until: |m: Mem, args: Args, i: int, r: int| word_of(self.closed, m, args, i),
            most: self.listed * self.page,
            listed: self.listed,
            page: self.page,
            dim: x.many,
            place: |m: Mem, args: Args, at: (int, int, int)|
                x.place(self.page_of(m, args, at.0, at.1) * self.page + at.1 % self.page, at.2),
            sound: |m: Mem, args: Args| self.sound(m, args),
        }
    }
}

/// Such tables keep the law of what is shown.
pub proof fn lemma_entries_lawful(t: EntryTables, x: EntryRun, codec: CodecId)
    requires
        0 < t.page && 0 <= t.listed,
    ensures
        t.shown(x, codec).lawful(),
{
    let s = t.shown(x, codec);
    reveal(PagesShown::lawful);
    vstd::arithmetic::mul::lemma_mul_nonnegative(t.listed, t.page);
    assert forall|m: Mem, args: Args, r: int| (s.sound)(m, args) && 0 <= r < s.requests implies (
    #[trigger] (s.first)(m, args, r)) <= (s.first)(m, args, r + 1) by {
        reveal(EntryTables::sound);
        assert(word_of(t.starts, m, args, r) <= word_of(t.starts, m, args, r + 1));
    }
    assert forall|m: Mem, args: Args, i: int, r: int|
        (s.sound)(m, args) && #[trigger] s.is_row(m, args, i, r) implies {
        &&& 0 <= (s.from)(m, args, i, r)
        &&& (s.until)(m, args, i, r) <= s.listed * s.page
        &&& s.many(m, args, i, r) <= s.most
    } by {
        reveal(EntryTables::sound);
        assert(t.has_row(m, args, i, r));
    }
}

// ---------------------------------------------------------------- What the program has
/// The array, the lists and the rows' numbers, as the program has them.
pub ghost struct EntryValues {
    /// The array, of any shape whose pages lie one behind the other.
    pub array: HloMeaning,
    /// The pages of each request's entries, `[requests, listed]`.
    pub lists: HloMeaning,
    /// How many blocks are closed at each row, one number a row.
    pub closed: HloMeaning,
}

/// **The program has them on chip `c`**, whole and in their order; `shape` is the array's and
/// `rows` how many rows the last has.
#[verifier::opaque]
pub open spec fn holds_entries(
    u: Lowered,
    (t, x): (EntryTables, EntryRun),
    v: EntryValues,
    c: int,
    (shape, rows): (Seq<u64>, u64),
) -> bool {
    let lists = seq![t.requests as u64, t.listed as u64];
    &&& numbers_of(v.array, u, x.array, c, shape, |i: HloIndex| flat(shape, i))
    &&& numbers_of(v.lists, u, t.table, c, lists, |i: HloIndex| flat(lists, i))
    &&& numbers_of(v.closed, u, t.closed, c, seq![rows], |i: HloIndex| flat(seq![rows], i))
}

/// The sizes: every number of a run is one of the array, and the integers are as wide as the
/// numbers whose bits they are.
#[verifier::opaque]
pub open spec fn entries_fit((t, x): (EntryTables, EntryRun), shape: Seq<u64>) -> bool {
    &&& 0 < t.page && 0 < t.requests <= u64::MAX && 0 <= t.listed <= u64::MAX
    &&& run_fits(x, shape, t.pages * t.page)
    &&& !float_format(t.table.element) && !float_format(t.closed.element)
}

/// Every number of a run is one of an array of this shape that has so many lines, and the integers
/// are as wide as the numbers whose bits they are.
#[verifier::opaque]
pub open spec fn run_fits(x: EntryRun, shape: Seq<u64>, lines: int) -> bool {
    &&& volume(shape) == lines * x.wide && 0 <= x.first && x.first + x.many <= x.wide
    &&& x.array.element is U8 || x.array.element is U16 || x.array.element is U32
    &&& float_format(x.of) && width(x.of) == width(x.array.element)
}

/// **The entries that a row reads**, the run's numbers of each.
#[verifier::opaque]
pub open spec fn entries_list(
    (t, x): (EntryTables, EntryRun),
    v: EntryValues,
    who: RequestOf,
) -> ListMeaning {
    |w: RunStart, c: int, i: int|
        run_of_lines(
            w,
            entries_of(
                ((v.array)(w), x.wide),
                ((v.lists)(w), t.page, c),
                who(w, i),
                (0, ((v.closed)(w).at)(c, seq![i])->Int_0),
            ),
            (x.first, x.many as int),
            (x.array.element, x.of),
        )
}

/// The word of the lists that names the page of an entry, and the row's number of closed blocks.
pub(crate) proof fn lemma_entry_words(
    u: Lowered,
    (t, x): (EntryTables, EntryRun),
    v: EntryValues,
    c: int,
    (shape, rows): (Seq<u64>, u64),
    (r, i): (ProgramLaunch, int),
    (q, k): (int, int),
)
    requires
        holds_entries(u, (t, x), v, c, (shape, rows)) && entries_fit((t, x), shape),
        u.happened(r) && 0 <= i < rows && 0 <= q < t.requests,
    ensures
        ((v.closed)(u.start(r)).at)(c, seq![i])->Int_0 == word_of(t.closed, r.m0, r.args, i),
        0 <= k < t.listed * t.page ==> ((v.lists)(u.start(r)).at)(c, seq![q, k / t.page])->Int_0
            == t.page_of(r.m0, r.args, q, k),
{
    reveal(holds_entries);
    reveal(entries_fit);
    reveal(numbers_of);
    reveal(inside);
    let lists = seq![t.requests as u64, t.listed as u64];
    lemma_flat_small(rows, 0, i, 0);
    assert(inside(seq![rows], seq![i]));
    if 0 <= k < t.listed * t.page {
        crate::proofs::last_rows::lemma_on_its_page(k, t.listed, t.page);
        lemma_flat_small(lists[0], lists[1], q, k / t.page);
        assert(inside(lists, seq![q, k / t.page]));
    }
}

/// The integer of a run as the program has it is what stands at the layout's place.
pub(crate) proof fn lemma_run_kept(
    u: Lowered,
    x: EntryRun,
    array: HloMeaning,
    c: int,
    (shape, lines): (Seq<u64>, int),
    r: ProgramLaunch,
    (line, e): (int, int),
)
    requires
        numbers_of(array, u, x.array, c, shape, |i: HloIndex| flat(shape, i)),
        run_fits(x, shape, lines) && u.happened(r) && 0 <= line < lines && 0 <= e < x.many,
    ensures
        ((array)(u.start(r)).at)(c, in_line(shape, x.wide, line, x.first + e)) == number_in(
            x.array,
            u,
            r,
            x.place(line, e),
        ),
{
    reveal(run_fits);
    lemma_line_inside(line, x.first + e, lines, x.wide);
    lemma_index_of(shape, x.place(line, e));
    reveal(numbers_of);
}

/// One number of a run: what the program has is what stands at the layout's place.
pub(crate) proof fn lemma_run_number(
    u: Lowered,
    x: EntryRun,
    array: HloMeaning,
    c: int,
    (shape, lines): (Seq<u64>, int),
    r: ProgramLaunch,
    (line, e): (int, int),
)
    requires
        numbers_of(array, u, x.array, c, shape, |i: HloIndex| flat(shape, i)),
        run_fits(x, shape, lines) && u.happened(r) && 0 <= line < lines && 0 <= e < x.many,
    ensures
        rebitten(
            u.start(r).decode,
            ((array)(u.start(r)).at)(c, in_line(shape, x.wide, line, x.first + e)),
            x.array.element,
            x.of,
        ) == number_in(
            ArrayIn { buffer: x.array.buffer, start: x.array.start, element: x.of },
            u,
            r,
            x.place(line, e),
        ),
{
    reveal(run_fits);
    lemma_run_kept(u, x, array, c, (shape, lines), r, (line, e));
    lemma_as_float(u, r, x.array, x.of, x.place(line, e));
}

/// How many entries a row reads, and that each has its page.
pub(crate) proof fn lemma_row_reads(
    u: Lowered,
    (t, x, codec): (EntryTables, EntryRun, CodecId),
    v: EntryValues,
    c: int,
    (shape, rows): (Seq<u64>, u64),
    who: RequestOf,
    (r, i): (ProgramLaunch, int),
)
    requires
        holds_entries(u, (t, x), v, c, (shape, rows)) && entries_fit((t, x), shape),
        rows_are(u, t.shown(x, codec), who) && u.happened(r) && u.item(r, i) && 0 <= i < rows,
    ensures
        ({
            let (w, q) = (u.start(r), who(u.start(r), i));
            let n = word_of(t.closed, r.m0, r.args, i);
            &&& t.has_row(r.m0, r.args, i, q) && 0 <= n <= t.listed * t.page
            &&& ((v.closed)(w).at)(c, seq![i])->Int_0 == n && (v.array)(w).ty.shape == shape
            &&& forall|k: int|
                0 <= k < n ==> 0 <= #[trigger] t.page_of(r.m0, r.args, q, k) < t.pages
        }),
{
    let (w, q, m, args) = (u.start(r), who(u.start(r), i), r.m0, r.args);
    reveal(rows_are);
    assert(t.has_row(m, args, i, q) && t.sound(m, args));
    lemma_entry_words(u, (t, x), v, c, (shape, rows), (r, i), (q, 0));
    let n = word_of(t.closed, m, args, i);
    assert(0 <= n <= t.listed * t.page) by {
        reveal(EntryTables::sound);
    }
    assert((v.array)(w).ty.shape == shape) by {
        reveal(holds_entries);
        reveal(numbers_of);
    }
    assert forall|k: int| 0 <= k < n implies 0 <= #[trigger] t.page_of(m, args, q, k) < t.pages by {
        assert(0 < t.page) by {
            reveal(entries_fit);
        }
        crate::proofs::last_rows::lemma_on_its_page(k, t.listed, t.page);
        reveal(EntryTables::sound);
        assert(t.names_page(m, args, q, k / t.page));
    }
}

/// Number `e` of entry `j` of a row's list stands at the place of the layout.
proof fn lemma_entry_placed(
    u: Lowered,
    (t, x, codec): (EntryTables, EntryRun, CodecId),
    v: EntryValues,
    c: int,
    (shape, rows): (Seq<u64>, u64),
    who: RequestOf,
    (r, i, j, e): (ProgramLaunch, int, int, int),
)
    requires
        holds_entries(u, (t, x), v, c, (shape, rows)) && entries_fit((t, x), shape),
        rows_are(u, t.shown(x, codec), who) && u.happened(r) && u.item(r, i) && 0 <= i < rows,
        0 <= j < word_of(t.closed, r.m0, r.args, i) && 0 <= e < x.many,
    ensures
        entries_list((t, x), v, who)(u.start(r), c, i)[j].get(e) == number_in(
            ArrayIn { buffer: x.array.buffer, start: x.array.start, element: x.of },
            u,
            r,
            x.place(t.page_of(r.m0, r.args, who(u.start(r), i), j) * t.page + j % t.page, e),
        ),
{
    reveal(entries_list);
    reveal(entries_of);
    let (w, q, m, args) = (u.start(r), who(u.start(r), i), r.m0, r.args);
    lemma_row_reads(u, (t, x, codec), v, c, (shape, rows), who, (r, i));
    lemma_entry_words(u, (t, x), v, c, (shape, rows), (r, i), (q, j));
    let (page, n) = (t.page_of(m, args, q, j), word_of(t.closed, m, args, i));
    assert(0 <= page < t.pages);
    reveal(entries_fit);
    crate::proofs::last_rows::lemma_on_its_page(j, t.listed, t.page);
    lemma_line_inside(page, j % t.page, t.pages, t.page);
    let line = page * t.page + j % t.page;
    let of = ((v.lists)(w), t.page, c);
    let all = entries_of(((v.array)(w), x.wide), of, q, (0, n));
    assert(entry_line(((v.lists)(w), c), t.page, (q, 0 + j)) == line);
    assert(0 <= x.first + e < x.wide) by {
        reveal(run_fits);
    }
    assert(all[j].get(x.first + e) == ((v.array)(w).at)(
        c,
        in_line(shape, x.wide, line, x.first + e),
    ));
    assert(entries_list((t, x), v, who)(w, c, i)[j].get(e) == rebitten(
        w.decode,
        all[j].get(x.first + e),
        x.array.element,
        x.of,
    ));
    assert(numbers_of(v.array, u, x.array, c, shape, |i: HloIndex| flat(shape, i))) by {
        reveal(holds_entries);
    }
    lemma_run_number(u, x, v.array, c, (shape, t.pages * t.page), r, (line, e));
}

/// The program's list has the numbers at the places of the layout.
pub(crate) proof fn lemma_entries_placed(
    u: Lowered,
    (t, x, codec): (EntryTables, EntryRun, CodecId),
    v: EntryValues,
    c: int,
    (shape, rows): (Seq<u64>, u64),
    who: RequestOf,
)
    requires
        holds_entries(u, (t, x), v, c, (shape, rows)) && entries_fit((t, x), shape),
        rows_are(u, t.shown(x, codec), who),
        forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) ==> 0 <= i < rows,
    ensures
        lists_the_places(u, (t.shown(x, codec), x.of), who, (entries_list((t, x), v, who), c)),
{
    reveal(entries_of);
    reveal(entries_list);
    let (s, l) = (t.shown(x, codec), entries_list((t, x), v, who));
    reveal(lists_the_places);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let (w, q) = (u.start(r), who(u.start(r), i));
        &&& l(w, c, i).len() == s.many(r.m0, r.args, i, q)
        &&& forall|j: int| 0 <= j < l(w, c, i).len() ==> (#[trigger] l(w, c, i)[j]).len() == s.dim
        &&& forall|j: int, e: int|
            0 <= j < l(w, c, i).len() && 0 <= e < s.dim ==> #[trigger] l(w, c, i)[j].get(e)
                == number_in(
                read_as(s, x.of),
                u,
                r,
                (s.place)(r.m0, r.args, (q, (s.from)(r.m0, r.args, i, q) + j, e)),
            )
    } by {
        let (w, q, m, args) = (u.start(r), who(u.start(r), i), r.m0, r.args);
        lemma_row_reads(u, (t, x, codec), v, c, (shape, rows), who, (r, i));
        assert forall|j: int, e: int| 0 <= j < l(w, c, i).len() && 0 <= e < s.dim implies (
        #[trigger] l(w, c, i)[j].get(e)) == number_in(
            read_as(s, x.of),
            u,
            r,
            (s.place)(m, args, (q, (s.from)(m, args, i, q) + j, e)),
        ) by {
            lemma_entry_placed(u, (t, x, codec), v, c, (shape, rows), who, (r, i, j, e));
        }
    }
}

/// **The port's members are the entries that the program has of the row's request**, one for each
/// block that is closed at the row (`port_lists`).
pub proof fn lemma_entries_listed(
    u: Lowered,
    p: nat,
    (t, x): (EntryTables, EntryRun),
    v: EntryValues,
    c: int,
    (shape, rows): (Seq<u64>, u64),
    who: RequestOf,
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs,
        shows_pages(u.k.inputs[p as int], t.shown(x, (u.rd.codec)(x.of))),
        holds_entries(u, (t, x), v, c, (shape, rows)) && entries_fit((t, x), shape),
        rows_are(u, t.shown(x, (u.rd.codec)(x.of)), who),
        forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) ==> 0 <= i < rows,
    ensures
        u.port_lists(p as int, c, x.of, entries_list((t, x), v, who)),
{
    let codec = (u.rd.codec)(x.of);
    lemma_entries_placed(u, (t, x, codec), v, c, (shape, rows), who);
    reveal(entries_fit);
    reveal(run_fits);
    lemma_pages_listed(u, p, (t.shown(x, codec), x.of), who, (entries_list((t, x), v, who), c));
}

} // verus!
