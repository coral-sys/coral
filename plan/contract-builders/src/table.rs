//! **What a build was compiled with** ([`BuildTable`]), and what a contract may take from it: a
//! number ([`number`]), the build of a list that takes a launch's rows ([`pick`]), and that the
//! contract has a word for each constant of its build (`stated`).
//!
//! What a reader has to know are `number_of`, `span` and `takes`, a line each. All else are checks
//! that can only refuse.
#![allow(
    clippy::len_zero,
    clippy::needless_range_loop,
    reason = "verified exec code keeps the forms that Verus has specifications for: `len() == 0`, and a loop by a counter of which its invariant speaks"
)]
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;

verus! {

/// The constants that a build was compiled with, as its line in the table of builds has them.
#[derive(Clone, Copy)]
pub struct BuildTable {
    /// The whole numbers that say what it computes.
    pub consts: &'static [(&'static str, usize)],
    /// Those that only set its speed.
    pub tune: &'static [(&'static str, usize)],
    /// The constants that are no whole number, each spelled as in the build's manifest.
    pub texts: &'static [(&'static str, &'static str)],
    /// The names of the numbers by which a list picks it: of one, the rows it takes; of two, `low`
    /// and `high`, where it takes `low < rows <= high`.
    pub picks: &'static [&'static str],
}

// ---------------------------------------------------------------- Words that a reader has to know
/// The number that the list `all` gives to `name`: that of the first entry called so.
pub closed spec fn listed(all: Seq<(&'static str, usize)>, name: Seq<char>) -> Option<usize>
    decreases all.len(),
{
    if all.len() == 0 {
        None
    } else if all[0].0@ == name {
        Some(all[0].1)
    } else {
        listed(all.drop_first(), name)
    }
}

/// The number that `b` was compiled with under `name`: one that says what it computes, else one
/// that sets its speed.
pub closed spec fn number_of(b: BuildTable, name: Seq<char>) -> Option<usize> {
    match listed(b.consts@, name) {
        Some(n) => Some(n),
        None => listed(b.tune@, name),
    }
}

/// `b` was compiled with the word `word` under `name`.
pub closed spec fn text_of(b: BuildTable, name: Seq<char>, word: Seq<char>) -> bool {
    exists|i: int|
        0 <= i < b.texts@.len() && (#[trigger] b.texts@[i]).0@ == name && b.texts@[i].1@ == word
}

/// `b` takes the launches of more than the first and at most the second number of rows. A build
/// that names one number takes just so many.
pub closed spec fn span(b: BuildTable) -> Option<(int, int)> {
    if b.picks@.len() == 1 {
        match number_of(b, b.picks@[0]@) {
            Some(n) => Some((n - 1, n as int)),
            None => None,
        }
    } else if b.picks@.len() == 2 {
        match (number_of(b, b.picks@[0]@), number_of(b, b.picks@[1]@)) {
            (Some(lo), Some(hi)) => Some((lo as int, hi as int)),
            _ => None,
        }
    } else {
        None
    }
}

/// `b` takes a launch of `rows` rows.
pub closed spec fn takes(b: BuildTable, rows: int) -> bool {
    span(b) matches Some((lo, hi)) && lo < rows <= hi
}

// ---------------------------------------------------------------- A build's constants
/// The number of `name` in `all`.
fn number_in(all: &[(&'static str, usize)], name: &str) -> (r: Option<usize>)
    ensures
        r == listed(all@, name@),
{
    let mut i = 0;
    proof {
        assert(all@.skip(0) =~= all@);
    }
    while i < all.len()
        invariant
            i <= all.len(),
            listed(all@, name@) == listed(all@.skip(i as int), name@),
        decreases all.len() - i,
    {
        proof {
            assert(all@.skip(i as int).drop_first() =~= all@.skip(i + 1));
        }
        if same_text(all[i].0, name) {
            return Some(all[i].1);
        }
        i += 1;
    }
    None
}

/// The number that `b` was compiled with under `name`.
pub fn number(b: &BuildTable, name: &str) -> (r: Result<usize, &'static str>)
    ensures
        r matches Ok(n) ==> number_of(*b, name@) == Some(n),
        r is Err ==> number_of(*b, name@) is None,
{
    if let Some(n) = number_in(b.consts, name) {
        return Ok(n);
    }
    match number_in(b.tune, name) {
        Some(n) => Ok(n),
        None => Err("the build has no whole number of this name"),
    }
}

/// Whether `b` was compiled with the word `word` under `name`.
fn has_word(b: &BuildTable, name: &str, word: &str) -> (r: bool)
    ensures
        r ==> text_of(*b, name@, word@),
{
    for i in 0..b.texts.len() {
        if same_text(b.texts[i].0, name) && same_text(b.texts[i].1, word) {
            assert(b.texts@[i as int].0@ == name@);
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------- A list of builds
/// The rows that `b` takes.
fn span_of(b: &BuildTable) -> (r: Result<(usize, usize), &'static str>)
    ensures
        r matches Ok(s) ==> span(*b) == Some((s.0 as int, s.1 as int)) && s.0 < s.1,
{
    let picks = b.picks;
    let (lo, hi) = if picks.len() == 1 {
        let n = number(b, picks[0])?;
        if n == 0 {
            return Err("a build of the list takes no size");
        }
        (n - 1, n)
    } else if picks.len() == 2 {
        (number(b, picks[0])?, number(b, picks[1])?)
    } else {
        return Err("the table does not say which rows a build of the list takes");
    };
    if lo < hi {
        Ok((lo, hi))
    } else {
        Err("a build of the list takes no size")
    }
}

/// The place of the first build of `list` that takes `rows` rows. Refused: a list whose builds do
/// not stand in rising order of the most that each takes, so that no other place of it would be a
/// better one.
pub fn pick(list: &[BuildTable], rows: usize) -> (r: Result<usize, &'static str>)
    ensures
        r matches Ok(i) ==> i < list.len() && takes(list@[i as int], rows as int) && forall|j: int|
            0 <= j < i ==> !takes(#[trigger] list@[j], rows as int),
{
    let (mut found, mut before): (Option<usize>, usize) = (None, 0);
    for i in 0..list.len()
        invariant
            found matches Some(f) ==> f < i && takes(list@[f as int], rows as int) && forall|j: int|

                0 <= j < f ==> !takes(#[trigger] list@[j], rows as int),
            found is None ==> forall|j: int|
                0 <= j < i ==> !takes(#[trigger] list@[j], rows as int),
    {
        let (lo, hi) = span_of(&list[i])?;
        if hi <= before {
            return Err(
                "the list is out of order: its builds stand in rising order of the most rows",
            );
        }
        before = hi;
        if found.is_none() && lo < rows && rows <= hi {
            found = Some(i);
        }
    }
    match found {
        Some(i) => Ok(i),
        None => Err("no build of the list takes so many rows"),
    }
}

/// The lists `one` and `two` have as many builds, and the two at each place take the same rows.
pub closed spec fn go_together(one: Seq<BuildTable>, two: Seq<BuildTable>) -> bool {
    one.len() == two.len() && forall|i: int|
        0 <= i < one.len() ==> span(#[trigger] one[i]) == span(two[i])
}

/// Whether the lists `one` and `two` go together.
pub fn together(one: &[BuildTable], two: &[BuildTable]) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> go_together(one@, two@),
{
    if one.len() != two.len() {
        return Err("the lists of a row go together, and one has more builds than the other");
    }
    for i in 0..one.len()
        invariant
            one.len() == two.len(),
            forall|j: int| 0 <= j < i ==> span(#[trigger] one@[j]) == span(two@[j]),
    {
        let (a, b) = (span_of(&one[i])?, span_of(&two[i])?);
        if a.0 != b.0 || a.1 != b.1 {
            return Err(
                "the lists of a row go together, and two builds at one place take other rows",
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- What a contract says of its
// build
/// What a contract says of one constant of its build.
#[derive(Clone, Copy)]
pub enum StatedWord {
    /// It was compiled with this number.
    Number(&'static str, usize),
    /// It was compiled with this word, spelled as the build's manifest spells it.
    Text(&'static str, &'static str),
    /// What is said is no number of 0 or more, and no word.
    Refused(&'static str),
}

impl StatedWord {
    /// The constant that it speaks of.
    pub closed spec fn name(self) -> Seq<char> {
        match self {
            StatedWord::Number(name, _)
            | StatedWord::Text(name, _)
            | StatedWord::Refused(name) => name@,
        }
    }

    /// It is true of `b`.
    pub closed spec fn holds(self, b: BuildTable) -> bool {
        match self {
            StatedWord::Number(name, n) => number_of(b, name@) == Some(n),
            StatedWord::Text(name, word) => text_of(b, name@, word@),
            StatedWord::Refused(_) => false,
        }
    }

    /// Whether it speaks of `name`.
    fn names(&self, name: &str) -> (r: bool)
        ensures
            r == (self.name() == name@),
    {
        match *self {
            StatedWord::Number(own, _)
            | StatedWord::Text(own, _)
            | StatedWord::Refused(own) => same_text(own, name),
        }
    }

    /// Whether it is true of `b`.
    fn asked(&self, b: &BuildTable) -> (r: Result<(), &'static str>)
        ensures
            r is Ok ==> self.holds(*b),
    {
        match *self {
            StatedWord::Number(name, n) => if number(b, name)? == n {
                Ok(())
            } else {
                Err("the build was compiled with another number than the contract says")
            },
            StatedWord::Refused(_) => Err(
                "a constant of a build is a number of 0 or more, or a word in quotes as its manifest spells it",
            ),
            StatedWord::Text(name, word) => if has_word(b, name, word) {
                Ok(())
            } else {
                Err("the build was not compiled with the word that the contract says")
            },
        }
    }
}

/// Whether one of `said` speaks of `name`.
pub closed spec fn spoken(said: Seq<StatedWord>, name: Seq<char>) -> bool {
    exists|i: int| 0 <= i < said.len() && (#[trigger] said[i]).name() == name
}

/// Whether one of `said` speaks of `name`.
fn is_spoken(said: &Vec<StatedWord>, name: &str) -> (r: bool)
    ensures
        r ==> spoken(said@, name@),
{
    for i in 0..said.len() {
        if said[i].names(name) {
            assert(said@[i as int].name() == name@);
            return true;
        }
    }
    false
}

/// Whether `name` is one of `all`.
fn is_among(all: &[&'static str], name: &str) -> (r: bool)
    ensures
        r ==> among(all@, name@),
{
    for i in 0..all.len() {
        if same_text(all[i], name) {
            assert(all@[i as int]@ == name@);
            return true;
        }
    }
    false
}

/// `name` is one of `all`.
pub closed spec fn among(all: Seq<&'static str>, name: Seq<char>) -> bool {
    exists|i: int| 0 <= i < all.len() && (#[trigger] all[i])@ == name
}

/// A contract has a word for the constant `name` of the build `b`: it says its value (`said`), or
/// took it from the build (`read`), or `b` was picked by it from a list (`chosen`).
pub closed spec fn answered(
    b: BuildTable,
    said: Seq<StatedWord>,
    read: Seq<&'static str>,
    chosen: bool,
    name: Seq<char>,
) -> bool {
    spoken(said, name) || among(read, name) || chosen && among(b.picks@, name)
}

/// Whether all of `said` is true of `b`.
fn all_hold(b: &BuildTable, said: &Vec<StatedWord>) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> forall|i: int| 0 <= i < said@.len() ==> (#[trigger] said@[i]).holds(*b),
{
    for i in 0..said.len()
        invariant
            forall|j: int| 0 <= j < i ==> (#[trigger] said@[j]).holds(*b),
    {
        said[i].asked(b)?;
    }
    Ok(())
}

/// Whether a contract has a word for the constant `name` of the build `b`.
fn is_answered(
    b: &BuildTable,
    said: &Vec<StatedWord>,
    read: &Vec<&'static str>,
    chosen: bool,
    name: &str,
) -> (r: bool)
    ensures
        r ==> answered(*b, said@, read@, chosen, name@),
{
    is_spoken(said, name) || is_among(read.as_slice(), name) || chosen && is_among(b.picks, name)
}

/// How a build table's name of a stride begins, of the elements from one place of a dimension to
/// the next.
const STRIDE_OF: &str = "stride_";

/// `stride_.. = 1`: the last dimension lies without gaps, and a contract need not say so.
pub closed spec fn dense(c: (&'static str, usize)) -> bool {
    c.1 == 1 && c.0@.len() >= 7 && c.0@.take(7) == STRIDE_OF@
}

/// Whether `c` is such a constant.
fn is_dense(c: (&'static str, usize)) -> (r: bool)
    ensures
        r ==> dense(c),
{
    let word = STRIDE_OF;
    if c.1 != 1 || word.unicode_len() != 7 || c.0.unicode_len() < 7 {
        return false;
    }
    for i in 0..7usize
        invariant
            word@ == STRIDE_OF@,
            word@.len() == 7,
            c.0@.len() >= 7,
            forall|j: int| 0 <= j < i ==> c.0@[j] == word@[j],
    {
        if c.0.get_char(i) != word.get_char(i) {
            return false;
        }
    }
    assert(c.0@.take(7) =~= word@);
    true
}

/// Whether it has one for each number of `b` that says what `b` computes, but for a dense
/// dimension.
fn numbers_answered(
    b: &BuildTable,
    said: &Vec<StatedWord>,
    read: &Vec<&'static str>,
    chosen: bool,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < b.consts@.len() ==> dense(#[trigger] b.consts@[i]) || answered(
                *b,
                said@,
                read@,
                chosen,
                b.consts@[i].0@,
            ),
{
    for i in 0..b.consts.len()
        invariant
            forall|j: int|
                0 <= j < i ==> dense(#[trigger] b.consts@[j]) || answered(
                    *b,
                    said@,
                    read@,
                    chosen,
                    b.consts@[j].0@,
                ),
    {
        if !is_dense(b.consts[i]) && !is_answered(b, said, read, chosen, b.consts[i].0) {
            return Err("the contract says nothing of a number that its build was compiled with");
        }
    }
    Ok(())
}

/// Whether it has one for each constant of `b` that is no whole number.
fn texts_answered(b: &BuildTable, said: &Vec<StatedWord>) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < b.texts@.len() ==> spoken(said@, (#[trigger] b.texts@[i]).0@),
{
    for i in 0..b.texts.len()
        invariant
            forall|j: int| 0 <= j < i ==> spoken(said@, (#[trigger] b.texts@[j]).0@),
    {
        if !is_spoken(said, b.texts[i].0) {
            return Err("the contract says nothing of a word that its build was compiled with");
        }
    }
    Ok(())
}

/// Whether all of `said` is true of `b`, and nothing that `b` was compiled with goes without a
/// word.
pub fn check_stated(
    b: &BuildTable,
    said: &Vec<StatedWord>,
    read: &Vec<&'static str>,
    chosen: bool,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> forall|i: int| 0 <= i < said@.len() ==> (#[trigger] said@[i]).holds(*b),
        r is Ok ==> forall|i: int|
            0 <= i < b.consts@.len() ==> dense(#[trigger] b.consts@[i]) || answered(
                *b,
                said@,
                read@,
                chosen,
                b.consts@[i].0@,
            ),
        r is Ok ==> forall|i: int|
            0 <= i < b.texts@.len() ==> spoken(said@, (#[trigger] b.texts@[i]).0@),
{
    all_hold(b, said)?;
    numbers_answered(b, said, read, chosen)?;
    texts_answered(b, said)
}

// ---------------------------------------------------------------- Tensor maps
/// The element of a tensor map.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MapElem {
    /// One byte: a value of any 8-bit format, or two of a 4-bit one.
    U8,
    /// 8 bytes.
    U64,
    /// f16.
    F16,
    /// bf16.
    Bf16,
    /// f32.
    F32,
    /// i32.
    I32,
    /// u32.
    U32,
    /// i64.
    I64,
    /// f32 in memory, each number rounded to 11 bits as the map loads it.
    Tf32,
}

/// Whether two elements are one.
fn same_elem(a: MapElem, b: MapElem) -> (r: bool)
    ensures
        r == (a == b),
{
    matches!(
        (a, b),
        (MapElem::U8, MapElem::U8) | (MapElem::U64, MapElem::U64) | (MapElem::F16, MapElem::F16) | (MapElem::Bf16, MapElem::Bf16) | (MapElem::F32, MapElem::F32)
        | (MapElem::I32, MapElem::I32) | (MapElem::U32, MapElem::U32) | (MapElem::I64, MapElem::I64) | (MapElem::Tf32, MapElem::Tf32)
    )
}

/// A map over elements `elem` with these `sizes` is one that a build was made for, whose map has
/// `own` and `fixed`. A size 0 is one that the build does not fix, and says so on both sides.
pub closed spec fn fits_map(
    own: MapElem,
    fixed: Seq<usize>,
    elem: MapElem,
    sizes: Seq<usize>,
) -> bool {
    own == elem && fixed == sizes
}

/// Whether a map over elements `elem` with these `sizes` is one that a build was made for.
pub fn map_fits(own: MapElem, fixed: &[usize], elem: Option<MapElem>, sizes: &Vec<usize>) -> (r:
    Result<(), &'static str>)
    ensures
        r is Ok ==> (elem matches Some(e) && fits_map(own, fixed@, e, sizes@)),
{
    let same = match elem {
        Some(elem) => same_elem(own, elem),
        None => false,
    };
    if !same {
        return Err("the buffer's format is not the tensor map's element");
    }
    if fixed.len() != sizes.len() {
        return Err("the tensor map has another number of sizes than the build's");
    }
    for i in 0..sizes.len()
        invariant
            fixed@.len() == sizes@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] fixed@[j] == sizes@[j],
    {
        if fixed[i] == 0 && sizes[i] != 0 {
            return Err(
                "the build does not fix this size of the tensor map, so nothing compares it: write 0",
            );
        }
        if fixed[i] != sizes[i] {
            return Err("the build fixes a size of the tensor map at another number, say that one");
        }
    }
    assert(fixed@ =~= sizes@);
    Ok(())
}

} // verus!
#[cfg(test)]
#[path = "table_tests.rs"]
mod tests;
