//! **What the kept rows of a pool are, as numbers** (`lines_of_numbers`, `lines_of_codes`), and
//! that the places of the pages that are read have them (`lemma_numbers_kept`, `lemma_codes_kept`).
//!
//! A pool has a line for each position. Its kept row stands there as the bits of bf16 numbers, or
//! in two arrays: codes with a power of two for each group of them, and the turned numbers behind
//! ([`super::kept_bytes`]). A row of which every number is one has all its powers, and none of them
//! is the byte that marks a row, so its place has no mark.
//!
//! Beside them, the step's tables as the contract's words take them (`calls_by`).
#[cfg(verus_keep_ghost)]
use super::{
    attention::*, block_of_pages::*, block_step::*, block_told::*, fronts::sums::deep,
    kept_bytes::*, last_pages::*, last_rows::*, rows::*, rows_stand::line_of_i32,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_multiples_vanish, lemma_div_pos_is_pos, lemma_fundamental_div_mod,
        lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The kept rows
/// What an array has in line `line`, whose lines have `wide` numbers.
pub(crate) open spec fn of_line(
    array: HloMeaning,
    wide: int,
    (w, c): (RunStart, int),
    line: int,
) -> spec_fn(int) -> HloNum {
    |x: int| (array(w).at)(c, in_line(array(w).ty.shape, wide, line, x))
}

/// Kept rows that stand as the bits of their numbers.
pub(crate) open spec fn lines_of_numbers(pool: HloMeaning, width: int) -> KeptLines {
    KeptLines {
        number: |w: RunStart, c: int, line: int, e: int|
            rebitten(
                w.decode,
                of_line(pool, width, (w, c), line)(e),
                pool(w).ty.element,
                Element::Bf16,
            ),
    }
}

/// How a line of bytes is laid out: `wide` of them, the first `codes` codes, `group` to a power.
pub(crate) open spec fn bytes_laid((wide, codes, group): (u64, u64, u64)) -> KeptSizes {
    KeptSizes { many: 0, places: 0, wide, codes, group }
}

/// Kept rows that stand as codes and powers of two, the turned numbers in an array of their own.
pub(crate) open spec fn lines_of_codes(
    (coded, turned): (HloMeaning, HloMeaning),
    (wide, codes, group): (u64, u64, u64),
) -> KeptLines {
    KeptLines {
        number: |w: RunStart, c: int, line: int, e: int|
            kept_number(
                w,
                (
                    of_line(coded, wide as int, (w, c), line),
                    of_line(turned, wide - codes, (w, c), line),
                ),
                bytes_laid((wide, codes, group)),
                e,
            ),
    }
}

// ---------------------------------------------------------------- The places have them
/// What the pages have at a place is what the array has in its line.
proof fn lemma_place_taken(
    z: PageSizes,
    (array, wide, lines): (HloMeaning, int, int),
    (read, seen): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (g, k): (int, int),
    (page_of, e): (int, int),
)
    requires
        takes_pages(z, (array, wide, lines), read, seen),
        0 <= g < z.groups && 0 <= k < z.places() && 0 <= e < wide,
        told_at(read(w), c, (g, k / z.lists.page)) == HloNum::Int(page_of),
        0 <= page_of && (page_of + 1) * z.lists.page <= lines,
    ensures
        deep(seen(w), c, g, k, e) == of_line(
            array,
            wide,
            (w, c),
            page_of * z.lists.page + k % z.lists.page,
        )(e),
{
    reveal(takes_pages);
    assert(number_at(seen(w), c, (g, k), e) == deep(seen(w), c, g, k, e));
}

/// **The places have the kept rows that stand as numbers.**
pub(crate) proof fn lemma_numbers_kept(
    u: GroupsRead,
    (pool, seen): (HloMeaning, HloMeaning),
    width: int,
    to: Ty,
)
    requires
        takes_pages(u.z, (pool, width, u.lines), u.read, seen) && u.marked is None,
        u.keys == means::bits_as(seen, to) && to.element is Bf16,
        forall|w: RunStart| (#[trigger] seen(w)).ty.element == pool(w).ty.element,
    ensures
        keys_of_pages(u, lines_of_numbers(pool, width), width),
{
    let kept = lines_of_numbers(pool, width);
    assert forall|w: RunStart, c: int, g: int, k: int|
        w.exact && 0 <= g < u.z.groups && 0 <= k < u.z.places() implies #[trigger] place_is_kept(
        u,
        kept,
        (w, c),
        (g, k),
        width,
    ) by {
        let page = u.z.lists.page;
        let of = told_at((u.read)(w), c, (g, k / page));
        let line = of->Int_0 * page + k % page;
        if of is Int && 0 <= of->Int_0 && (of->Int_0 + 1) * page <= u.lines {
            assert forall|e: int| 0 <= e < width implies #[trigger] number_at(
                (u.keys)(w),
                c,
                (g, k),
                e,
            ) == (kept.number)(w, c, line, e) by {
                let from = (pool, width, u.lines);
                lemma_place_taken(u.z, from, (u.read, seen), (w, c), (g, k), (of->Int_0, e));
                assert(seen(w).ty.element == pool(w).ty.element);
            }
        }
    }
    reveal(keys_of_pages);
}

/// The groups of a line of bytes: number `e` is of one of them, and group `x` begins with one.
pub(crate) proof fn lemma_groups_of_codes(z: KeptSizes, (e, x): (int, int))
    requires
        z.right(),
    ensures
        0 <= e < z.codes ==> 0 <= e / z.group as int && e / (z.group as int) < z.groups(),
        0 <= x < z.groups() ==> 0 <= x * z.group < z.codes && (x * z.group) / z.group as int == x,
{
    let (n, group) = (z.groups(), z.group as int);
    lemma_fundamental_div_mod(z.codes as int, group);
    lemma_mul_is_commutative(group, n);
    assert(z.codes == n * group);
    if 0 <= e < z.codes {
        lemma_div_pos_is_pos(e, group);
        lemma_multiply_divide_lt(e, group, n);
    }
    if 0 <= x < n {
        lemma_mul_nonnegative(x, group);
        lemma_mul_inequality(x + 1, n, group);
        lemma_mul_is_distributive_add_other_way(group, x, 1);
        lemma_mul_basics(group);
        lemma_div_multiples_vanish(x, group);
        lemma_mul_is_commutative(group, x);
    }
}

/// A line of codes of which every number is one has all its powers, none of them the mark's.
pub(crate) proof fn lemma_line_has_its_powers(
    w: RunStart,
    of: (spec_fn(int) -> HloNum, spec_fn(int) -> HloNum),
    z: KeptSizes,
)
    requires
        z.right(),
        forall|e: int| 0 <= e < z.wide ==> (#[trigger] kept_number(w, of, z, e)) is Real,
    ensures
        place_known(of.0, z) && !has_none(of.0, z),
{
    assert forall|x: int| z.codes <= x < z.codes + z.groups() implies is_power(
        #[trigger] (of.0)(x),
    ) by {
        let e = (x - z.codes) * z.group;
        lemma_groups_of_codes(z, (e, x - z.codes));
        assert(kept_number(w, of, z, e) is Real);
        assert(z.codes + e / z.group as int == x);
    }
}

/// **The places have the kept rows that stand as codes, and no mark where all are numbers.**
pub(crate) proof fn lemma_codes_kept(
    u: GroupsRead,
    (coded, turned): (HloMeaning, HloMeaning),
    seen: (HloMeaning, HloMeaning),
    (z, marked): (KeptSizes, HloMeaning),
)
    requires
        z.right() && z.many == u.z.groups && z.places == u.z.places() && u.marked == Some(marked),
        takes_pages(u.z, (coded, z.wide as int, u.lines), u.read, seen.0),
        takes_pages(u.z, (turned, z.wide - z.codes, u.lines), u.read, seen.1),
        makes_kept_rows((u.keys, marked), seen, z),
    ensures
        keys_of_pages(
            u,
            lines_of_codes((coded, turned), (z.wide, z.codes, z.group)),
            z.wide as int,
        ),
{
    let kept = lines_of_codes((coded, turned), (z.wide, z.codes, z.group));
    assert forall|w: RunStart, c: int, g: int, k: int|
        w.exact && 0 <= g < u.z.groups && 0 <= k < u.z.places() implies #[trigger] place_is_kept(
        u,
        kept,
        (w, c),
        (g, k),
        z.wide as int,
    ) by {
        let page = u.z.lists.page;
        let of = told_at((u.read)(w), c, (g, k / page));
        let line = of->Int_0 * page + k % page;
        if of is Int && 0 <= of->Int_0 && (of->Int_0 + 1) * page <= u.lines && line_is_numbers(
            kept,
            (w, c),
            line,
            z.wide as int,
        ) {
            let pools = (coded, turned);
            lemma_place_of_codes(u, pools, seen, (z, marked), (w, c), (g, k, of->Int_0));
        }
    }
    reveal(keys_of_pages);
}

/// One place of them.
proof fn lemma_place_of_codes(
    u: GroupsRead,
    (coded, turned): (HloMeaning, HloMeaning),
    seen: (HloMeaning, HloMeaning),
    (z, marked): (KeptSizes, HloMeaning),
    (w, c): (RunStart, int),
    (g, k, page_of): (int, int, int),
)
    requires
        z.right() && z.many == u.z.groups && z.places == u.z.places() && u.marked == Some(marked),
        takes_pages(u.z, (coded, z.wide as int, u.lines), u.read, seen.0),
        takes_pages(u.z, (turned, z.wide - z.codes, u.lines), u.read, seen.1),
        makes_kept_rows((u.keys, marked), seen, z),
        w.exact && 0 <= g < u.z.groups && 0 <= k < u.z.places(),
        told_at((u.read)(w), c, (g, k / u.z.lists.page)) == HloNum::Int(page_of),
        0 <= page_of && (page_of + 1) * u.z.lists.page <= u.lines,
        line_is_numbers(
            lines_of_codes((coded, turned), (z.wide, z.codes, z.group)),
            (w, c),
            page_of * u.z.lists.page + k % u.z.lists.page,
            z.wide as int,
        ),
    ensures
        has_the_line(
            u,
            lines_of_codes((coded, turned), (z.wide, z.codes, z.group)),
            (w, c),
            (g, k),
            (page_of * u.z.lists.page + k % u.z.lists.page, z.wide as int),
        ),
{
    let kept = lines_of_codes((coded, turned), (z.wide, z.codes, z.group));
    let line = page_of * u.z.lists.page + k % u.z.lists.page;
    let of = (at_place(seen.0, w, c, g, k), at_place(seen.1, w, c, g, k));
    let at = ((w, c), (g, k));
    assert forall|e: int| 0 <= e < z.wide implies #[trigger] kept_number(w, of, z, e) == (
    kept.number)(w, c, line, e) && kept_number(w, of, z, e) is Real by {
        lemma_groups_of_codes(z, (e, 0));
        if e < z.codes {
            let (from, power) = ((coded, z.wide as int, u.lines), z.codes + e / z.group as int);
            lemma_place_taken(u.z, from, (u.read, seen.0), at.0, at.1, (page_of, e));
            lemma_place_taken(u.z, from, (u.read, seen.0), at.0, at.1, (page_of, power));
        } else {
            let from = (turned, z.wide - z.codes, u.lines);
            lemma_place_taken(u.z, from, (u.read, seen.1), at.0, at.1, (page_of, e - z.codes));
        }
        reveal(line_is_numbers);
        assert((kept.number)(w, c, line, e) is Real);
    }
    lemma_line_has_its_powers(w, of, z);
    assert(place_right((u.keys, marked), seen, z, w, (c, g, k))) by {
        reveal(makes_kept_rows);
    }
    assert(told_at(marked(w), c, (g, k)) == cell(marked(w), c, g, k));
    assert forall|e: int| 0 <= e < z.wide implies #[trigger] number_at((u.keys)(w), c, (g, k), e)
        == (kept.number)(w, c, line, e) by {
        assert(kept_number(w, of, z, e) is Real);
        assert(number_at((u.keys)(w), c, (g, k), e) == deep((u.keys)(w), c, g, k, e));
    }
}

// ---------------------------------------------------------------- The step's tables
/// The step's tables in a run on a chip, in the words that a contract's facts are said in: the
/// array twice, where a call of a kernel has the queries and the pool, then the lists, the lengths
/// and the first rows.
pub(crate) open spec fn calls_by(
    z: PagedSizes,
    array: HloMeaning,
    (lists, lens, starts): (HloMeaning, HloMeaning, HloMeaning),
) -> spec_fn(RunStart, int) -> PagedCall {
    |w: RunStart, c: int|
        PagedCall { z, xs: seq![array(w), array(w), lists(w), lens(w), starts(w)], chip: c }
}

/// **They are the calls that the read and the rows are said of.**
pub(crate) proof fn lemma_calls(
    z: PagedSizes,
    array: HloMeaning,
    (lists, lens, starts): (HloMeaning, HloMeaning, HloMeaning),
    (rows, requests, listed): (u64, u64, u64),
    (page, lines): (u64, int),
    a: crate::proofs::last_rows::LastRows,
)
    requires
        z.rows == rows && z.requests == requests && z.listed == listed && z.page == page,
        z.pages == lines / page as int && lines % page as int == 0 && 0 <= lines <= i32::MAX,
        0 < page && listed * page <= i32::MAX && 0 < a.places && 0 < a.wide,
        requests < u64::MAX && typed_as(starts, line_of_i32((requests + 1) as u64)),
        typed_as(lens, line_of_i32(requests)),
        typed_as(lists, Ty { element: Element::I32, shape: seq![requests, listed] }),
    ensures
        calls_of(
            calls_by(z, array, (lists, lens, starts)),
            (
                ListSizes { requests: requests as int, listed: listed as int, page: page as int },
                lines,
                a,
            ),
            lists,
        ),
        calls_of_step(calls_by(z, array, (lists, lens, starts)), (starts, lens), (rows, requests)),
{
    lemma_fundamental_div_mod(lines, page as int);
    lemma_mul_is_commutative(lines / page as int, page as int);
    let calls = calls_by(z, array, (lists, lens, starts));
    assert forall|w: RunStart, c: int|
        (#[trigger] calls(w, c)).xs[2].ty.shape == seq![requests, listed] by {
        reveal(typed_as);
    }
    reveal(calls_of);
    reveal(calls_of_step);
}

} // verus!
