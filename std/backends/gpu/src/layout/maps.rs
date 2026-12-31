//! **The tensor maps of a kernel, read from its manifest** ([`with_maps`]), by verified code. A map
//! is a parameter of its own (`param <name> tmap 16`) or lies in a struct, whose table has a run of
//! 128 bytes for it. A map's `tmap` line gives its sizes, and `carry` lines say which argument
//! holds a named size:
//!
//! ```text
//! family tmap <name> <u8|f16|bf16|f32|tf32> dims <size>.. strides <packed|size..> box <size>.. swizzle <none|32b|64b|128b> l2 <none|64b|128b|256b>
//!     [oob <zero|nan>] [in <struct> <first byte>] <read|write>
//! family carry <name> in <param> <first byte>
//! ```
//!
//! A size is a number, a name that exactly one `carry` line assigns to an argument, or `mul(a,b)`,
//! `min(a,b)` or `ceil(a,<number>)` of sizes, where `ceil` is the quotient rounded up. Sizes are
//! listed innermost first. A map that is in no struct is the parameter with the map's name.
//!
//! It is proved of each map that is read that some line of the manifest names the map's place, and
//! that the map has what each word of that line says (`map_says`): every size step by step
//! (`size_says`), down to the argument that a name stands for (`named`). Refused, with the
//! parameter's index: a map without a line or with two, a malformed line, a name that no `carry`
//! line or more than one defines, and a name that is assigned to a pointer or a flag. A `tmap` line
//! that belongs to no map is refused too.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use crate::layout::args::{args_before, runs_before, ParamSays};
#[cfg(verus_keep_ghost)]
use crate::layout::args::{args_ask, rows_ask};
#[cfg(verus_keep_ghost)]
use crate::layout::{by_value_view, elem_bytes, layout_view, maps_in, ByValueView, ByteRun};
use crate::layout::{elem_bytes_of, ByValue, Holds, Map, SizeExpr, StructBytes};
use crate::lt::lines::fields;
#[cfg(verus_keep_ghost)]
use crate::lt::lines::spec_fields;
use coral_plan_devices::slot_asks::ArgumentKind;
use crate::layout::words::{is_word, Word};
#[cfg(verus_keep_ghost)]
use crate::layout::words::word_is;
use coral_kernel_manifest::{eq_bytes, number, ManifestSpan, ParamLine};
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::{spec_number, tok_eq};
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};

verus! {

// ---------------------------------------------------------------- The words
/// The word at `f` is `w`.
spec fn spells(b: Seq<u8>, f: (int, int), w: Seq<u8>) -> bool {
    tok_eq(b, f.0, f.1, w)
}

/// Executable form of `spells`.
fn field_is_word(b: &[u8], f: (usize, usize), w: &[u8]) -> (r: bool)
    requires
        f.0 <= f.1 <= b@.len(),
    ensures
        r == spells(b@, (f.0 as int, f.1 as int), w@),
{
    eq_bytes(b, f.0, f.1, w)
}

// ---------------------------------------------------------------- The lines
/// A manifest's bytes, its `family` and `param` lines, and the description of each parameter.
#[derive(Clone, Copy)]
pub struct KernelLines<'a> {
    /// The manifest.
    pub b: &'a [u8],
    /// Its `family` lines, each without the word `family`.
    pub family: &'a [ManifestSpan],
    /// Its `param` lines.
    pub params: &'a [ParamLine],
    /// How each parameter takes its arguments, one entry for each `param` line.
    pub says: &'a [ParamSays],
}

/// The contents of [`KernelLines`] as sequences, for specifications.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by specifications only"))]
pub struct KernelLinesView {
    /// [`KernelLines::b`].
    pub b: Seq<u8>,
    /// [`KernelLines::family`].
    pub family: Seq<ManifestSpan>,
    /// [`KernelLines::params`].
    pub params: Seq<ParamLine>,
    /// [`KernelLines::says`].
    pub says: Seq<ParamSays>,
}

impl KernelLines<'_> {
    /// The same contents as sequences.
    // verus-lint: allow(no-new-open-spec): the four slices as sequences, which the reader of the files names one by one
    pub open spec fn v(self) -> KernelLinesView {
        KernelLinesView { b: self.b@, family: self.family@, params: self.params@, says: self.says@ }
    }
}

/// The words of `family` line `j`.
spec fn words(c: KernelLinesView, j: int) -> Seq<(int, int)> {
    spec_fields(c.b, c.family[j].start as int, c.family[j].end as int)
}

/// The positions `f` of words, as `int`s.
spec fn places(f: Seq<(usize, usize)>) -> Seq<(int, int)> {
    f.map_values(|x: (usize, usize)| (x.0 as int, x.1 as int))
}

/// Every word of `f` lies in the manifest.
spec fn inside(c: KernelLinesView, f: Seq<(usize, usize)>) -> bool {
    forall|i: int| 0 <= i < f.len() ==> (#[trigger] f[i]).0 <= f[i].1 <= c.b.len()
}

/// The words of line `j`; `None` when the line does not lie in the manifest.
fn words_of(c: &KernelLines, j: usize) -> (r: Option<Vec<(usize, usize)>>)
    requires
        j < c.family@.len(),
    ensures
        r matches Some(f) ==> places(f@) == words(c.v(), j as int) && inside(c.v(), f@),
{
    let s = c.family[j];
    if s.start > s.end || s.end > c.b.len() {
        return None;
    }
    let f = fields(c.b, s.start, s.end);
    assert(places(f@) =~= words(c.v(), j as int));
    Some(f)
}

/// The word at `f` is the name of parameter `p`.
spec fn names_param(c: KernelLinesView, f: (int, int), p: int) -> bool {
    let n = c.params[p].name;
    spells(c.b, f, c.b.subrange(n.start as int, n.end as int))
}

/// Executable form of `names_param`.
fn field_is_param_name(c: &KernelLines, f: (usize, usize), p: usize) -> (r: bool)
    requires
        f.0 <= f.1 <= c.b@.len() && p < c.params@.len(),
    ensures
        r ==> names_param(c.v(), (f.0 as int, f.1 as int), p as int),
{
    let n = c.params[p].name;
    if n.start > n.end || n.end > c.b.len() {
        return false;
    }
    field_is_word(c.b, f, slice_subrange(c.b, n.start, n.end))
}

// ---------------------------------------------------------------- Which argument a size's name is
/// Argument `a` of a launch is the number at byte `at` of parameter `p`: the parameter itself, at
/// byte 0, or a number in a struct.
spec fn number_at(c: KernelLinesView, p: int, at: int, a: int) -> bool {
    match c.says[p] {
        ParamSays::One(k) => at == 0 && k.kind is Number && a == args_ask(c.says, p).len(),
        ParamSays::Rows(r) => exists|i: int|
            0 <= i < r@.len() && (#[trigger] r@[i]).at == at && r@[i].run is Number && a
                == args_ask(c.says, p).len() + rows_ask(r@, i).len(),
    }
}

/// Line `j` is a `carry` line for the name at `w`, whether or not the rest of the line is well
/// formed.
spec fn carries_name(c: KernelLinesView, j: int, w: (int, int)) -> bool {
    words(c, j).len() >= 2 && word_is(c.b, words(c, j)[0], Word::Carry) && spells(
        c.b,
        words(c, j)[1],
        c.b.subrange(w.0, w.1),
    )
}

/// Line `j` is `carry <name> in <param> <byte>` and assigns the name at `w` to argument `a`.
spec fn carries(c: KernelLinesView, j: int, w: (int, int), a: int) -> bool {
    &&& carries_name(c, j, w) && words(c, j).len() == 5 && word_is(c.b, words(c, j)[2], Word::In)
    &&& spec_number(c.b, words(c, j)[4].0, words(c, j)[4].1, u32::MAX as u64) matches Some(at)
        && exists|p: int|
        0 <= p < c.params.len() && #[trigger] names_param(c, words(c, j)[3], p) && number_at(
            c,
            p,
            at as int,
            a,
        )
}

/// **The name at `w` stands for argument `a`**: one `carry` line says so, and no other `carry` line
/// has that name.
#[verifier::opaque]
spec fn named(c: KernelLinesView, w: (int, int), a: int) -> bool {
    exists|j: int|
        0 <= j < c.family.len() && #[trigger] carries(c, j, w, a) && forall|k: int|
            0 <= k < c.family.len() && #[trigger] carries_name(c, k, w) ==> k == j
}

/// The argument that is the number at byte `at` of parameter `p` (`number_at`); `None` when there
/// is no number there, or its index does not fit in 32 bits.
fn number_of(c: &KernelLines, p: usize, at: u32) -> (r: Option<u32>)
    requires
        p < c.says@.len(),
    ensures
        r matches Some(a) ==> number_at(c.v(), p as int, at as int, a as int),
{
    let before = args_before(c.says, p)?;
    match &c.says[p] {
        ParamSays::One(k) => if at == 0 && matches!(k.kind, ArgumentKind::Number { .. }) && before
            <= 0xffff_ffff {
            Some(before as u32)
        } else {
            None
        },
        ParamSays::Rows(r) => {
            let mut i: usize = 0;
            while i < r.len()
                invariant
                    i <= r@.len() && p < c.says@.len() && c.says@[p as int] == ParamSays::Rows(*r)
                        && before == args_ask(c.says@, p as int).len(),
                decreases r@.len() - i,
            {
                if r[i].at == at {
                    if !matches!(r[i].run, Holds::Number) {
                        return None;
                    }
                    let a = before.checked_add(runs_before(r.as_slice(), i))?;
                    if a > 0xffff_ffff {
                        return None;
                    }
                    assert(number_at(c.v(), p as int, at as int, a as int)) by {
                        assert(c.v().says[p as int] == ParamSays::Rows(*r));
                        assert(r@[i as int].at == at && r@[i as int].run is Number);
                    }
                    return Some(a as u32);
                }
                i += 1;
            }
            None
        },
    }
}

/// The argument that the `carry` line with the words `f` assigns its name to; `None` when the line
/// has another form than `carry <name> in <param> <byte>`, or when no number is at that place.
fn carried(
    c: &KernelLines,
    f: &[(usize, usize)],
    Ghost(j): Ghost<int>,
    Ghost(w): Ghost<(int, int)>,
) -> (r: Option<u32>)
    requires
        inside(c.v(), f@) && places(f@) == words(c.v(), j) && carries_name(c.v(), j, w)
            && c.says@.len() == c.params@.len(),
    ensures
        r matches Some(a) ==> carries(c.v(), j, w, a as int),
{
    assert(forall|i: int|
        0 <= i < f@.len() ==> words(c.v(), j)[i] == (#[trigger] f@[i].0 as int, f@[i].1 as int));
    assert(words(c.v(), j).len() == f@.len());
    if f.len() != 5 || !is_word(c.b, f[2], Word::In) {
        return None;
    }
    let at = number(c.b, f[4].0, f[4].1, u32::MAX as u64)?;
    let mut p: usize = 0;
    while p < c.params.len()
        invariant
            p <= c.params@.len() && c.says@.len() == c.params@.len() && f@.len() == 5 && inside(
                c.v(),
                f@,
            ),
            words(c.v(), j)[3] == (f@[3].0 as int, f@[3].1 as int) && words(c.v(), j).len() == 5,
            carries_name(c.v(), j, w) && word_is(c.b@, words(c.v(), j)[2], Word::In),
            spec_number(c.b@, words(c.v(), j)[4].0, words(c.v(), j)[4].1, u32::MAX as u64) == Some(
                at,
            ) && at <= u32::MAX,
        decreases c.params@.len() - p,
    {
        if field_is_param_name(c, f[3], p) {
            let a = number_of(c, p, at as u32)?;
            assert(names_param(c.v(), words(c.v(), j)[3], p as int));
            return Some(a);
        }
        p += 1;
    }
    None
}

/// The argument that the name at `w` stands for (`named`); `None` when no `carry` line defines it,
/// or more than one, or the one that does is refused.
fn named_of(c: &KernelLines, w: (usize, usize)) -> (r: Option<u32>)
    requires
        w.0 <= w.1 <= c.b@.len() && c.says@.len() == c.params@.len(),
    ensures
        r matches Some(a) ==> named(c.v(), (w.0 as int, w.1 as int), a as int),
{
    let ghost at = (w.0 as int, w.1 as int);
    let name = slice_subrange(c.b, w.0, w.1);
    let mut found: Option<u32> = None;
    let ghost mut by: int = 0;
    let mut j: usize = 0;
    while j < c.family.len()
        invariant
            j <= c.family@.len() && c.says@.len() == c.params@.len(),
            name@ == c.b@.subrange(at.0, at.1),
            found is None ==> forall|k: int| 0 <= k < j ==> !#[trigger] carries_name(c.v(), k, at),
            found matches Some(a) ==> 0 <= by < j && carries(c.v(), by, at, a as int) && forall|
                k: int,
            |
                0 <= k < j && #[trigger] carries_name(c.v(), k, at) ==> k == by,
        decreases c.family@.len() - j,
    {
        let f = words_of(c, j)?;
        assert(forall|i: int|
            0 <= i < f@.len() ==> words(c.v(), j as int)[i] == (#[trigger]
                f@[i].0 as int,
                f@[i].1 as int,
            ));
        assert(words(c.v(), j as int).len() == f@.len());
        if f.len() >= 2 && is_word(c.b, f[0], Word::Carry) && field_is_word(c.b, f[1], name) {
            assert(carries_name(c.v(), j as int, at));
            if found.is_some() {
                return None;
            }
            found = Some(carried(c, f.as_slice(), Ghost(j as int), Ghost(at))?);
            proof {
                by = j as int;
            }
        }
        j += 1;
    }
    proof {
        reveal(named);
    }
    found
}

// ---------------------------------------------------------------- A size
/// The first comma from byte `i` on, before `e`, that is inside no inner bracket, where `d`
/// brackets are open at `i`. `e` when there is none.
spec fn comma(b: Seq<u8>, i: int, e: int, d: int) -> int
    decreases e - i,
{
    if i >= e {
        e
    } else if b[i] == 44 && d == 0 {
        i
    } else {
        comma(
            b,
            i + 1,
            e,
            if b[i] == 40 {
                d + 1
            } else if b[i] == 41 {
                d - 1
            } else {
                d
            },
        )
    }
}

/// Executable form of `comma`.
fn find_comma(b: &[u8], s: usize, e: usize) -> (r: usize)
    requires
        s <= e <= b@.len(),
    ensures
        r == comma(b@, s as int, e as int, 0) && s <= r <= e,
{
    let mut i = s;
    let mut d: i128 = 0;
    while i < e
        invariant
            s <= i <= e <= b@.len(),
            -(i - s) <= d <= i - s,
            comma(b@, s as int, e as int, 0) == comma(b@, i as int, e as int, d as int),
        decreases e - i,
    {
        if b[i] == 44 && d == 0 {
            return i;
        }
        if b[i] == 40 {
            d += 1;
        } else if b[i] == 41 {
            d -= 1;
        }
        i += 1;
    }
    e
}

/// `steps` is a prefix of `more`.
spec fn grows(steps: Seq<SizeExpr>, more: Seq<SizeExpr>) -> bool {
    steps.len() <= more.len() && forall|i: int|
        0 <= i < steps.len() ==> #[trigger] more[i] == steps[i]
}

/// **The bytes `s..e` describe step `k` of `steps`**: a number, a name that stands for the step's
/// argument, or `mul`, `min` or `ceil`, whose operands describe the steps that step `k` names.
spec fn size_says(c: KernelLinesView, s: int, e: int, steps: Seq<SizeExpr>, k: int) -> bool
    decreases e - s,
{
    0 <= k < steps.len() && match steps[k] {
        SizeExpr::Constant(n) => spec_number(c.b, s, e, u64::MAX) == Some(n),
        SizeExpr::Arg(a) => s < e && named(c, (s, e), a as int),
        SizeExpr::Times(x, y) => pair_says(c, s, e, Word::Mul, steps, x as int, y as int),
        SizeExpr::Least(x, y) => pair_says(c, s, e, Word::Min, steps, x as int, y as int),
        SizeExpr::CeilDiv(x, n) => {
            let m = comma(c.b, s + 5, e - 1, 0);
            &&& s + 5 <= m < e - 1 && word_is(c.b, (s, s + 5), Word::Ceil) && c.b[e - 1] == 41
            &&& size_says(c, s + 5, m, steps, x as int) && spec_number(c.b, m + 1, e - 1, u64::MAX)
                == Some(n)
        },
    }
}

/// The bytes `s..e` are `<word>`, two sizes with a comma between them, and `)`. The word has 4
/// bytes, its opening bracket included, and the two sizes describe the steps `x` and `y`.
spec fn pair_says(
    c: KernelLinesView,
    s: int,
    e: int,
    word: Word,
    steps: Seq<SizeExpr>,
    x: int,
    y: int,
) -> bool
    decreases e - s, 0int,
{
    let m = comma(c.b, s + 4, e - 1, 0);
    &&& s + 4 <= m < e - 1 && word_is(c.b, (s, s + 4), word) && c.b[e - 1] == 41
    &&& size_says(c, s + 4, m, steps, x) && size_says(c, m + 1, e - 1, steps, y)
}

/// Bytes that describe a step of `steps` describe the same step of a longer list.
proof fn lemma_size_more(
    c: KernelLinesView,
    s: int,
    e: int,
    steps: Seq<SizeExpr>,
    more: Seq<SizeExpr>,
    k: int,
)
    requires
        size_says(c, s, e, steps, k) && grows(steps, more),
    ensures
        size_says(c, s, e, more, k),
    decreases e - s, 1int,
{
    assert(more[k] == steps[k]);
    match steps[k] {
        SizeExpr::Constant(_) | SizeExpr::Arg(_) => {},
        SizeExpr::Times(x, y) => lemma_pair_more(
            c,
            (s, e),
            Word::Mul,
            steps,
            more,
            x as int,
            y as int,
        ),
        SizeExpr::Least(x, y) => lemma_pair_more(
            c,
            (s, e),
            Word::Min,
            steps,
            more,
            x as int,
            y as int,
        ),
        SizeExpr::CeilDiv(x, _) => {
            lemma_size_more(c, s + 5, comma(c.b, s + 5, e - 1, 0), steps, more, x as int);
        },
    }
}

/// `lemma_size_more` for both sizes of a pair.
proof fn lemma_pair_more(
    c: KernelLinesView,
    at: (int, int),
    word: Word,
    steps: Seq<SizeExpr>,
    more: Seq<SizeExpr>,
    x: int,
    y: int,
)
    requires
        pair_says(c, at.0, at.1, word, steps, x, y) && grows(steps, more),
    ensures
        pair_says(c, at.0, at.1, word, more, x, y),
    decreases at.1 - at.0, 0int,
{
    let (s, e) = at;
    let m = comma(c.b, s + 4, e - 1, 0);
    lemma_size_more(c, s + 4, m, steps, more, x);
    lemma_size_more(c, m + 1, e - 1, steps, more, y);
}

/// Appends step `x` and returns its index; `None` when the index does not fit.
fn push_step(steps: &mut Vec<SizeExpr>, x: SizeExpr) -> (r: Option<u32>)
    ensures
        grows(old(steps)@, final(steps)@),
        r matches Some(k) ==> k < final(steps)@.len() && final(steps)@[k as int] == x && k == old(
            steps,
        )@.len(),
{
    let k = steps.len();
    if k >= 0xffff_ffff {
        return None;
    }
    steps.push(x);
    Some(k as u32)
}

/// Whether the bytes `s..e` begin with `word`, of `n` bytes, and end with a closing bracket after
/// it.
fn bracketed(b: &[u8], s: usize, e: usize, n: usize, word: Word) -> (r: bool)
    requires
        s <= e <= b@.len(),
    ensures
        r ==> s + n < e && word_is(b@, (s as int, s + n), word) && b@[e - 1] == 41,
{
    e - s > n && is_word(b, (s, s + n), word) && b[e - 1] == 41
}

/// Reads the two sizes after a word of 4 bytes (`pair_says`), and appends their steps.
fn pair_of(
    c: &KernelLines,
    s: usize,
    e: usize,
    Ghost(word): Ghost<Word>,
    steps: &mut Vec<SizeExpr>,
) -> (r: Option<(u32, u32)>)
    requires
        s <= e <= c.b@.len() && c.says@.len() == c.params@.len(),
        s + 4 < e && word_is(c.b@, (s as int, s + 4), word) && c.b@[e - 1] == 41,
    ensures
        grows(old(steps)@, final(steps)@),
        r matches Some(x) ==> pair_says(
            c.v(),
            s as int,
            e as int,
            word,
            final(steps)@,
            x.0 as int,
            x.1 as int,
        ),
    decreases e - s, 0int,
{
    let m = find_comma(c.b, s + 4, e - 1);
    if m >= e - 1 {
        return None;
    }
    let x = size_of(c, s + 4, m, steps)?;
    let ghost first = steps@;
    let y = size_of(c, m + 1, e - 1, steps)?;
    proof {
        lemma_size_more(c.v(), s + 4, m as int, first, steps@, x as int);
    }
    Some((x, y))
}

/// **Reads the size that the bytes `s..e` describe**: appends its step after the steps that it is
/// made of, and returns its index.
fn size_of(c: &KernelLines, s: usize, e: usize, steps: &mut Vec<SizeExpr>) -> (r: Option<u32>)
    requires
        s <= e <= c.b@.len() && c.says@.len() == c.params@.len(),
    ensures
        grows(old(steps)@, final(steps)@),
        r matches Some(k) ==> size_says(c.v(), s as int, e as int, final(steps)@, k as int),
    decreases e - s, 1int,
{
    if let Some(n) = number(c.b, s, e, u64::MAX) {
        return push_step(steps, SizeExpr::Constant(n));
    }
    if bracketed(c.b, s, e, 4, Word::Mul) {
        let (x, y) = pair_of(c, s, e, Ghost(Word::Mul), steps)?;
        let ghost before = steps@;
        let k = push_step(steps, SizeExpr::Times(x, y))?;
        proof {
            lemma_pair_more(
                c.v(),
                (s as int, e as int),
                Word::Mul,
                before,
                steps@,
                x as int,
                y as int,
            );
        }
        return Some(k);
    }
    if bracketed(c.b, s, e, 4, Word::Min) {
        let (x, y) = pair_of(c, s, e, Ghost(Word::Min), steps)?;
        let ghost before = steps@;
        let k = push_step(steps, SizeExpr::Least(x, y))?;
        proof {
            lemma_pair_more(
                c.v(),
                (s as int, e as int),
                Word::Min,
                before,
                steps@,
                x as int,
                y as int,
            );
        }
        return Some(k);
    }
    if bracketed(c.b, s, e, 5, Word::Ceil) {
        let m = find_comma(c.b, s + 5, e - 1);
        if m >= e - 1 {
            return None;
        }
        let x = size_of(c, s + 5, m, steps)?;
        let n = number(c.b, m + 1, e - 1, u64::MAX)?;
        let ghost before = steps@;
        let k = push_step(steps, SizeExpr::CeilDiv(x, n))?;
        proof {
            lemma_size_more(c.v(), s + 5, m as int, before, steps@, x as int);
        }
        return Some(k);
    }
    if s == e {
        return None;
    }
    let a = named_of(c, (s, e))?;
    push_step(steps, SizeExpr::Arg(a))
}

/// The words of `f` from `at` on describe the steps `idx`, one word for each.
spec fn sizes_say(
    c: KernelLinesView,
    f: Seq<(int, int)>,
    at: int,
    steps: Seq<SizeExpr>,
    idx: Seq<u32>,
) -> bool {
    at + idx.len() <= f.len() && forall|i: int|
        0 <= i < idx.len() ==> size_says(
            c,
            f[at + i].0,
            f[at + i].1,
            steps,
            #[trigger] idx[i] as int,
        )
}

/// `lemma_size_more` for each of the steps `idx`.
proof fn lemma_sizes_more(
    c: KernelLinesView,
    f: Seq<(int, int)>,
    at: int,
    steps: Seq<SizeExpr>,
    more: Seq<SizeExpr>,
    idx: Seq<u32>,
)
    requires
        sizes_say(c, f, at, steps, idx) && grows(steps, more),
    ensures
        sizes_say(c, f, at, more, idx),
{
    assert forall|i: int| 0 <= i < idx.len() implies size_says(
        c,
        f[at + i].0,
        f[at + i].1,
        more,
        #[trigger] idx[i] as int,
    ) by {
        lemma_size_more(c, f[at + i].0, f[at + i].1, steps, more, idx[i] as int);
    }
}

/// Reads the `count` sizes that the words of `f` from `at` on describe: appends their steps, and
/// returns their indices.
fn sizes_of_words(
    c: &KernelLines,
    f: &[(usize, usize)],
    at: usize,
    count: usize,
    steps: &mut Vec<SizeExpr>,
) -> (r: Option<Vec<u32>>)
    requires
        inside(c.v(), f@) && c.says@.len() == c.params@.len() && at <= f@.len(),
    ensures
        grows(old(steps)@, final(steps)@),
        r matches Some(x) ==> x@.len() == count && sizes_say(
            c.v(),
            places(f@),
            at as int,
            final(steps)@,
            x@,
        ),
{
    let ghost start = steps@;
    let len = f.len();
    if len - at < count {
        return None;
    }
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < count
        invariant
            i <= count && at + count <= len && len == f@.len() && out@.len() == i && start == old(
                steps,
            )@,
            inside(c.v(), f@) && c.says@.len() == c.params@.len(),
            grows(start, steps@) && sizes_say(c.v(), places(f@), at as int, steps@, out@),
        decreases count - i,
    {
        let w = f[at + i];
        let ghost before = steps@;
        let k = size_of(c, w.0, w.1, steps)?;
        proof {
            lemma_sizes_more(c.v(), places(f@), at as int, before, steps@, out@);
            assert(places(f@)[at + i] == (w.0 as int, w.1 as int));
        }
        out.push(k);
        i += 1;
    }
    Some(out)
}

// ---------------------------------------------------------------- A map's line
/// The word at `f` names the element type with the driver's code `code`.
spec fn elem_says(b: Seq<u8>, f: (int, int), code: u32) -> bool {
    ||| word_is(b, f, Word::U8) && code == 0
    ||| word_is(b, f, Word::F16) && code == 6
    ||| word_is(b, f, Word::F32) && code == 7
    ||| word_is(b, f, Word::Bf16) && code == 9
    ||| word_is(b, f, Word::Tf32) && code == 11
}

/// The word at `f`, the number of bytes of a swizzle, names the one with the driver's code `code`.
spec fn swizzle_says(b: Seq<u8>, f: (int, int), code: u32) -> bool {
    ||| word_is(b, f, Word::Nothing) && code == 0
    ||| word_is(b, f, Word::B32) && code == 1
    ||| word_is(b, f, Word::B64) && code == 2
    ||| word_is(b, f, Word::B128) && code == 3
}

/// The word at `f`, the number of bytes of an L2 promotion, names the one with the driver's code
/// `code`.
spec fn l2_says(b: Seq<u8>, f: (int, int), code: u32) -> bool {
    ||| word_is(b, f, Word::Nothing) && code == 0
    ||| word_is(b, f, Word::B64) && code == 1
    ||| word_is(b, f, Word::B128) && code == 2
    ||| word_is(b, f, Word::B256) && code == 3
}

/// The strides of a packed map: each is the size of the next inner dimension times the stride of
/// that dimension, where the innermost dimension's stride is the bytes of an element.
spec fn packed_strides(m: Map, steps: Seq<SizeExpr>) -> bool {
    m.strides@.len() == m.dims@.len() - 1 && forall|i: int|
        0 <= i < m.strides@.len() ==> #[trigger] m.strides@[i] < steps.len() && packed_stride(
            m,
            steps,
            i,
        )
}

/// Stride `i` of a packed map is what `packed_strides` says.
spec fn packed_stride(m: Map, steps: Seq<SizeExpr>, i: int) -> bool {
    match steps[m.strides@[i] as int] {
        SizeExpr::Times(x, y) => x == m.dims@[i] && if i == 0 {
            y < steps.len() && match steps[y as int] {
                SizeExpr::Constant(n) => Some(n) == elem_bytes(m.elem),
                _ => false,
            }
        } else {
            y == m.strides@[i - 1]
        },
        _ => false,
    }
}

/// The index of the word `box` in the line of a map with `rank` dimensions: after `packed` or the
/// `rank - 1` strides.
spec fn box_at(c: KernelLinesView, f: Seq<(int, int)>, rank: int) -> int {
    5 + rank + if word_is(c.b, f[5 + rank], Word::Packed) {
        1
    } else {
        rank - 1
    }
}

/// The words `f` from `t` on are the end of a map's line. They give its place, byte `at` of
/// parameter `p`, and whether the kernel writes through it.
spec fn ends(
    c: KernelLinesView,
    f: Seq<(int, int)>,
    t: int,
    p: int,
    at: int,
    written: bool,
) -> bool {
    let own = !word_is(c.b, f[t], Word::In);
    let u = if own {
        t
    } else {
        t + 3
    };
    &&& f.len() == u + 1
    &&& if own {
        at == 0 && names_param(c, f[1], p) && word_is(
            c.b,
            (c.params[p].kind.start as int, c.params[p].kind.end as int),
            Word::Tmap,
        )
    } else {
        names_param(c, f[t + 1], p) && spec_number(c.b, f[t + 2].0, f[t + 2].1, u32::MAX as u64)
            == Some(at as u64) && 0 <= at <= u32::MAX
    }
    &&& if written {
        word_is(c.b, f[u], Word::Write)
    } else {
        word_is(c.b, f[u], Word::Read)
    }
}

/// The words of `f` after the sizes of the dimensions give the strides of `m`: the word `packed`,
/// or one size for each stride.
#[verifier::opaque]
spec fn strides_say(c: KernelLinesView, f: Seq<(int, int)>, steps: Seq<SizeExpr>, m: Map) -> bool {
    let rank = m.dims@.len() as int;
    if word_is(c.b, f[5 + rank], Word::Packed) {
        packed_strides(m, steps)
    } else {
        m.strides@.len() == rank - 1 && sizes_say(c, f, 5 + rank, steps, m.strides@)
    }
}

/// The words `f` from `y` on give a map's swizzle, L2 promotion and fill, which is 0 when the line
/// has no `oob`, and the rest of the line starts at `t`.
#[verifier::opaque]
spec fn codes_say(
    c: KernelLinesView,
    f: Seq<(int, int)>,
    y: int,
    codes: (u32, u32, u32),
    t: int,
) -> bool {
    let filled = word_is(c.b, f[y + 4], Word::Oob);
    &&& y + 4 < f.len() && word_is(c.b, f[y], Word::Swizzle) && swizzle_says(c.b, f[y + 1], codes.0)
        && word_is(c.b, f[y + 2], Word::L2) && l2_says(c.b, f[y + 3], codes.1)
    &&& t == y + 4 + if filled {
        2int
    } else {
        0
    }
    &&& if filled {
        y + 5 < f.len() && (codes.2 == 0 && word_is(c.b, f[y + 5], Word::Zero) || codes.2 == 1
            && word_is(c.b, f[y + 5], Word::Nan))
    } else {
        codes.2 == 0
    }
}

/// The words `f` begin a map's line: `tmap`, a name, the element type, `dims` with the sizes, and
/// `strides`; after the strides come `box` and the sizes of the block that one transfer moves.
#[verifier::opaque]
spec fn sizes_line(c: KernelLinesView, f: Seq<(int, int)>, steps: Seq<SizeExpr>, m: Map) -> bool {
    let rank = m.dims@.len() as int;
    &&& 1 <= rank <= 5 && word_is(c.b, f[0], Word::Tmap) && elem_says(c.b, f[2], m.elem) && word_is(
        c.b,
        f[3],
        Word::Dims,
    ) && word_is(c.b, f[4 + rank], Word::Strides)
    &&& sizes_say(c, f, 4, steps, m.dims@) && word_is(c.b, f[box_at(c, f, rank)], Word::Box)
        && m.tile@.len() == rank && sizes_say(c, f, box_at(c, f, rank) + 1, steps, m.tile@)
}

/// **Line `j` describes map `m`, which lies at byte `at` of parameter `p`**, word by word: its
/// sizes, its strides, its codes, and at the end its place and whether the kernel reads or writes
/// through it.
#[verifier::opaque]
spec fn map_says(
    c: KernelLinesView,
    j: int,
    steps: Seq<SizeExpr>,
    m: Map,
    p: int,
    at: int,
) -> bool {
    let f = words(c, j);
    let y = box_at(c, f, m.dims@.len() as int) + 1 + m.dims@.len();
    &&& sizes_line(c, f, steps, m) && strides_say(c, f, steps, m)
    &&& exists|t: int| #[trigger]
        codes_say(c, f, y, (m.swizzle, m.l2, m.fill), t) && ends(c, f, t, p, at, m.written)
}

/// `strides_say` holds of a longer list of steps too.
proof fn lemma_strides_more(
    c: KernelLinesView,
    f: Seq<(int, int)>,
    steps: Seq<SizeExpr>,
    more: Seq<SizeExpr>,
    m: Map,
)
    requires
        strides_say(c, f, steps, m) && grows(steps, more),
    ensures
        strides_say(c, f, more, m),
{
    reveal(strides_say);
    let rank = m.dims@.len() as int;
    if word_is(c.b, f[5 + rank], Word::Packed) {
        assert forall|i: int| 0 <= i < m.strides@.len() implies #[trigger] m.strides@[i]
            < more.len() && packed_stride(m, more, i) by {
            assert(m.strides@[i] < steps.len() && packed_stride(m, steps, i));
            assert(more[m.strides@[i] as int] == steps[m.strides@[i] as int]);
        }
    } else {
        lemma_sizes_more(c, f, 5 + rank, steps, more, m.strides@);
    }
}

/// `map_says` holds of a longer list of steps too.
proof fn lemma_map_more(
    c: KernelLinesView,
    j: int,
    steps: Seq<SizeExpr>,
    more: Seq<SizeExpr>,
    m: Map,
    p: int,
    at: int,
)
    requires
        map_says(c, j, steps, m, p, at) && grows(steps, more),
    ensures
        map_says(c, j, more, m, p, at),
{
    reveal(map_says);
    let (f, rank) = (words(c, j), m.dims@.len() as int);
    lemma_strides_more(c, f, steps, more, m);
    assert(sizes_line(c, f, more, m)) by {
        reveal(sizes_line);
        lemma_sizes_more(c, f, 4, steps, more, m.dims@);
        lemma_sizes_more(c, f, box_at(c, f, rank) + 1, steps, more, m.tile@);
    }
}

/// The code of the element type that the word at `f` names; `None` for another word.
fn elem_of(b: &[u8], f: (usize, usize)) -> (r: Option<u32>)
    requires
        f.0 <= f.1 <= b@.len(),
    ensures
        r matches Some(x) ==> elem_says(b@, (f.0 as int, f.1 as int), x),
{
    if is_word(b, f, Word::U8) {
        Some(0)
    } else if is_word(b, f, Word::F16) {
        Some(6)
    } else if is_word(b, f, Word::F32) {
        Some(7)
    } else if is_word(b, f, Word::Bf16) {
        Some(9)
    } else if is_word(b, f, Word::Tf32) {
        Some(11)
    } else {
        None
    }
}

/// The code of the swizzle that the word at `f` names; `None` for another word.
fn swizzle_of(b: &[u8], f: (usize, usize)) -> (r: Option<u32>)
    requires
        f.0 <= f.1 <= b@.len(),
    ensures
        r matches Some(x) ==> swizzle_says(b@, (f.0 as int, f.1 as int), x),
{
    if is_word(b, f, Word::Nothing) {
        Some(0)
    } else if is_word(b, f, Word::B32) {
        Some(1)
    } else if is_word(b, f, Word::B64) {
        Some(2)
    } else if is_word(b, f, Word::B128) {
        Some(3)
    } else {
        None
    }
}

/// The code of the L2 promotion that the word at `f` names; `None` for another word.
fn l2_of(b: &[u8], f: (usize, usize)) -> (r: Option<u32>)
    requires
        f.0 <= f.1 <= b@.len(),
    ensures
        r matches Some(x) ==> l2_says(b@, (f.0 as int, f.1 as int), x),
{
    if is_word(b, f, Word::Nothing) {
        Some(0)
    } else if is_word(b, f, Word::B64) {
        Some(1)
    } else if is_word(b, f, Word::B128) {
        Some(2)
    } else if is_word(b, f, Word::B256) {
        Some(3)
    } else {
        None
    }
}

/// Appends the steps of the strides of a packed map with element type `elem` and the sizes `dims`,
/// and returns the strides' indices.
fn packed_of(elem: u32, dims: &[u32], steps: &mut Vec<SizeExpr>) -> (r: Option<Vec<u32>>)
    requires
        1 <= dims@.len(),
    ensures
        grows(old(steps)@, final(steps)@),
        r matches Some(x) ==> forall|m: Map|
            #![trigger packed_strides(m, final(steps)@)]
            m.elem == elem && m.dims@ == dims@ && m.strides@ == x@ ==> packed_strides(
                m,
                final(steps)@,
            ),
{
    let ghost start = steps@;
    let len = dims.len();
    let bytes = elem_bytes_of(elem)?;
    let mut below = push_step(steps, SizeExpr::Constant(bytes))?;
    let ghost first = below;
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < len - 1
        invariant
            len == dims@.len() && i <= len - 1 && out@.len() == i && start == old(steps)@ && grows(
                start,
                steps@,
            ),
            first < steps@.len() && steps@[first as int] == SizeExpr::Constant(bytes) && Some(bytes)
                == elem_bytes(elem),
            below == if i == 0 {
                first
            } else {
                out@[i - 1]
            },
            forall|k: int|
                0 <= k < i ==> #[trigger] out@[k] < steps@.len() && steps@[out@[k] as int]
                    == SizeExpr::Times(
                    dims@[k],
                    if k == 0 {
                        first
                    } else {
                        out@[k - 1]
                    },
                ),
        decreases dims@.len() - i,
    {
        below = push_step(steps, SizeExpr::Times(dims[i], below))?;
        out.push(below);
        i += 1;
    }
    proof {
        assert forall|m: Map|
            #![trigger packed_strides(m, steps@)]
            m.elem == elem && m.dims@ == dims@ && m.strides@ == out@ implies packed_strides(
            m,
            steps@,
        ) by {
            assert forall|k: int| 0 <= k < m.strides@.len() implies #[trigger] m.strides@[k]
                < steps@.len() && packed_stride(m, steps@, k) by {
                assert(steps@[out@[k] as int] == SizeExpr::Times(
                    dims@[k],
                    if k == 0 {
                        first
                    } else {
                        out@[k - 1]
                    },
                ));
            }
        }
    }
    Some(out)
}

/// The swizzle, the L2 promotion and the fill that the words `f` from `y` on give, and the index of
/// the word after them.
fn codes_of(c: &KernelLines, f: &[(usize, usize)], y: usize) -> (r: Option<
    ((u32, u32, u32), usize),
>)
    requires
        inside(c.v(), f@),
    ensures
        r matches Some(x) ==> codes_say(c.v(), places(f@), y as int, x.0, x.1 as int),
{
    let len = f.len();
    if len < 5 || y > len - 5 {
        return None;
    }
    assert(forall|i: int|
        0 <= i < f@.len() ==> places(f@)[i] == (#[trigger] f@[i].0 as int, f@[i].1 as int));
    if !is_word(c.b, f[y], Word::Swizzle) || !is_word(c.b, f[y + 2], Word::L2) {
        return None;
    }
    let (swizzle, l2) = (swizzle_of(c.b, f[y + 1])?, l2_of(c.b, f[y + 3])?);
    proof {
        reveal(codes_say);
    }
    if !is_word(c.b, f[y + 4], Word::Oob) {
        return Some(((swizzle, l2, 0), y + 4));
    }
    if y + 5 >= len {
        return None;
    }
    if is_word(c.b, f[y + 5], Word::Zero) {
        Some(((swizzle, l2, 0), y + 6))
    } else if is_word(c.b, f[y + 5], Word::Nan) {
        Some(((swizzle, l2, 1), y + 6))
    } else {
        None
    }
}

/// Whether the kernel writes through the map whose line ends with the words `f` from `t` on; `None`
/// when they are not the end of a line for the map at byte `at` of parameter `p`.
fn ends_of(c: &KernelLines, f: &[(usize, usize)], t: usize, p: usize, at: u32) -> (r: Option<bool>)
    requires
        inside(c.v(), f@) && f@.len() >= 2 && p < c.params@.len(),
    ensures
        r matches Some(x) ==> ends(c.v(), places(f@), t as int, p as int, at as int, x),
{
    if t >= f.len() {
        return None;
    }
    let u = if is_word(c.b, f[t], Word::In) {
        if f.len() - t != 4 || !field_is_param_name(c, f[t + 1], p) {
            return None;
        }
        if number(c.b, f[t + 2].0, f[t + 2].1, u32::MAX as u64)? != at as u64 {
            return None;
        }
        t + 3
    } else {
        let k = c.params[p].kind;
        if f.len() - t != 1 || at != 0 || !field_is_param_name(c, f[1], p) || k.start > k.end
            || k.end > c.b.len() || !is_word(c.b, (k.start, k.end), Word::Tmap) {
            return None;
        }
        t
    };
    if is_word(c.b, f[u], Word::Write) {
        Some(true)
    } else if is_word(c.b, f[u], Word::Read) {
        Some(false)
    } else {
        None
    }
}

/// The number of dimensions of a map: how many words of `f` from word 4 on come before the word
/// `strides`, counted up to 6, which is more than a map may have.
fn rank_of(b: &[u8], f: &[(usize, usize)]) -> (r: usize)
    requires
        forall|i: int| 0 <= i < f@.len() ==> (#[trigger] f@[i]).0 <= f@[i].1 <= b@.len(),
    ensures
        r <= 6,
{
    let mut n: usize = 0;
    while n < 6 && 4 + n < f.len() && !is_word(b, f[4 + n], Word::Strides)
        invariant
            n <= 6,
            forall|i: int| 0 <= i < f@.len() ==> (#[trigger] f@[i]).0 <= f@[i].1 <= b@.len(),
        decreases 6 - n,
    {
        n += 1;
    }
    n
}

/// Reads the strides that the words `f` give a map with element type `elem` and the sizes `dims`,
/// and returns their indices and the index of the word after them.
fn strides_of(
    c: &KernelLines,
    f: &[(usize, usize)],
    elem: u32,
    dims: &[u32],
    steps: &mut Vec<SizeExpr>,
) -> (r: Option<(Vec<u32>, usize)>)
    requires
        inside(c.v(), f@) && c.says@.len() == c.params@.len() && 1 <= dims@.len() <= 5 && 5
            + dims@.len() < f@.len(),
    ensures
        grows(old(steps)@, final(steps)@),
        r matches Some(x) ==> x.1 == box_at(c.v(), places(f@), dims@.len() as int) && forall|m: Map|

            #![trigger strides_say(c.v(), places(f@), final(steps)@, m)]
            m.elem == elem && m.dims@ == dims@ && m.strides@ == x.0@ ==> strides_say(
                c.v(),
                places(f@),
                final(steps)@,
                m,
            ),
{
    let rank = dims.len();
    let w = f[5 + rank];
    assert(places(f@)[5 + rank] == (w.0 as int, w.1 as int));
    proof {
        reveal(strides_say);
    }
    if is_word(c.b, w, Word::Packed) {
        let x = packed_of(elem, dims, steps)?;
        assert(forall|m: Map|
            #![trigger strides_say(c.v(), places(f@), steps@, m)]
            m.elem == elem && m.dims@ == dims@ && m.strides@ == x@ ==> packed_strides(m, steps@));
        Some((x, 5 + rank + 1))
    } else {
        let x = sizes_of_words(c, f, 5 + rank, rank - 1, steps)?;
        Some((x, 5 + rank + (rank - 1)))
    }
}

/// **The map that line `j`, with the words `f`, describes** at byte `at` of parameter `p`.
fn map_of_line(
    c: &KernelLines,
    f: &[(usize, usize)],
    Ghost(j): Ghost<int>,
    p: usize,
    at: u32,
    steps: &mut Vec<SizeExpr>,
) -> (r: Option<Map>)
    requires
        inside(c.v(), f@) && places(f@) == words(c.v(), j) && c.says@.len() == c.params@.len() && p
            < c.params@.len(),
    ensures
        grows(old(steps)@, final(steps)@),
        r matches Some(m) ==> map_says(c.v(), j, final(steps)@, m, p as int, at as int),
{
    let ghost g = places(f@);
    let b = c.b;
    let (len, rank) = (f.len(), rank_of(b, f));
    if rank < 1 || rank > 5 || len < 7 + rank || !is_word(b, f[0], Word::Tmap) || !is_word(
        b,
        f[3],
        Word::Dims,
    ) || !is_word(b, f[4 + rank], Word::Strides) {
        return None;
    }
    let elem = elem_of(b, f[2])?;
    assert(g[0] == (f@[0].0 as int, f@[0].1 as int) && g[2] == (f@[2].0 as int, f@[2].1 as int)
        && g[3] == (f@[3].0 as int, f@[3].1 as int));
    assert(g[4 + rank] == (f@[4 + rank].0 as int, f@[4 + rank].1 as int));
    let dims = sizes_of_words(c, f, 4, rank, steps)?;
    let ghost s1 = steps@;
    let (strides, x) = strides_of(c, f, elem, dims.as_slice(), steps)?;
    let ghost s2 = steps@;
    if x >= len || !is_word(b, f[x], Word::Box) {
        return None;
    }
    assert(g[x as int] == (f@[x as int].0 as int, f@[x as int].1 as int));
    let tile = sizes_of_words(c, f, x + 1, rank, steps)?;
    let ghost s3 = steps@;
    let ((swizzle, l2, fill), t) = codes_of(c, f, x + 1 + rank)?;
    let written = ends_of(c, f, t, p, at)?;
    let m = Map { elem, dims, strides, tile, swizzle, l2, fill, written };
    proof {
        lemma_line(c.v(), j, g, (s1, s2, s3), m, (t as int, p as int, at as int));
    }
    Some(m)
}

/// The parts of a line, each read while the list of steps grew, together describe the map by the
/// final list.
proof fn lemma_line(
    c: KernelLinesView,
    j: int,
    f: Seq<(int, int)>,
    s: (Seq<SizeExpr>, Seq<SizeExpr>, Seq<SizeExpr>),
    m: Map,
    end: (int, int, int),
)
    requires
        f == words(c, j) && grows(s.0, s.1) && grows(s.1, s.2) && 1 <= m.dims@.len() <= 5
            && m.tile@.len() == m.dims@.len(),
        word_is(c.b, f[0], Word::Tmap) && elem_says(c.b, f[2], m.elem) && word_is(
            c.b,
            f[3],
            Word::Dims,
        ) && word_is(c.b, f[4 + m.dims@.len() as int], Word::Strides),
        sizes_say(c, f, 4, s.0, m.dims@) && strides_say(c, f, s.1, m),
        word_is(c.b, f[box_at(c, f, m.dims@.len() as int)], Word::Box) && sizes_say(
            c,
            f,
            box_at(c, f, m.dims@.len() as int) + 1,
            s.2,
            m.tile@,
        ),
        codes_say(
            c,
            f,
            box_at(c, f, m.dims@.len() as int) + 1 + m.dims@.len(),
            (m.swizzle, m.l2, m.fill),
            end.0,
        ),
        ends(c, f, end.0, end.1, end.2, m.written),
    ensures
        map_says(c, j, s.2, m, end.1, end.2),
{
    lemma_sizes_more(c, f, 4, s.0, s.1, m.dims@);
    lemma_sizes_more(c, f, 4, s.1, s.2, m.dims@);
    lemma_strides_more(c, f, s.1, s.2, m);
    assert(sizes_line(c, f, s.2, m)) by {
        reveal(sizes_line);
    }
    reveal(map_says);
}

// ---------------------------------------------------------------- The maps of a kernel
/// **Map `m`, with its sizes in `steps`, is the manifest's map at byte `at` of parameter `p`**: a
/// line describes it.
spec fn map_read(c: KernelLinesView, steps: Seq<SizeExpr>, m: Map, p: int, at: int) -> bool {
    exists|j: int| 0 <= j < c.family.len() && #[trigger] map_says(c, j, steps, m, p, at)
}

/// Of the first `n` runs of `v`, each that holds a map has its own map from the manifest. `v` lists
/// these maps in the order of their bytes, and no others.
spec fn maps_to(c: KernelLinesView, v: ByValue, n: int) -> bool {
    let spans = v.fields.spans@;
    &&& v.maps@.len() == maps_in(spans, n)
    &&& forall|i: int|
        0 <= i < n && (#[trigger] spans[i]).run is Map ==> map_read(
            c,
            v.steps@,
            v.maps@[maps_in(spans, i) as int],
            v.param as int,
            spans[i].at as int,
        )
}

/// **Every map of `v` is as the manifest describes it.**
pub closed spec fn maps_said(c: KernelLinesView, v: ByValue) -> bool {
    v.param < c.params.len() && maps_to(c, v, v.fields.spans@.len() as int)
}

/// If `maps_said` holds of a parameter, it has as many maps as runs that hold one, and the index of
/// each such run's map (`maps_in`) is in range.
pub(crate) proof fn lemma_maps_counted(c: KernelLinesView, v: ByValue)
    requires
        maps_said(c, v),
    ensures
        v.maps@.len() == maps_in(v.fields.spans@, v.fields.spans@.len() as int),
        forall|i: int|
            0 <= i < v.fields.spans@.len() && (#[trigger] v.fields.spans@[i]).run is Map
                ==> maps_in(v.fields.spans@, i) < v.maps@.len(),
{
    let spans = v.fields.spans@;
    assert forall|i: int| 0 <= i < spans.len() && (#[trigger] spans[i]).run is Map implies maps_in(
        spans,
        i,
    ) < v.maps@.len() by {
        lemma_maps_in(spans, i, spans.len() as int);
    }
}

/// `v` without its maps and their steps.
// verus-lint: allow(no-new-open-spec): two fields emptied, compared with the parameters that the table gives
pub open spec fn without_maps(v: ByValueView) -> ByValueView {
    ByValueView { steps: Seq::empty(), maps: Seq::empty(), ..v }
}

/// Each parameter of `l` without its maps and their steps.
// verus-lint: allow(no-new-open-spec): the same of each
pub open spec fn all_without_maps(l: Seq<ByValueView>) -> Seq<ByValueView> {
    l.map_values(|v: ByValueView| without_maps(v))
}

/// When run `i`, which holds a map, is among the first `n`, `maps_in` at `n` counts it.
proof fn lemma_maps_in(spans: Seq<ByteRun>, i: int, n: int)
    requires
        0 <= i < n && spans[i].run is Map,
    ensures
        maps_in(spans, i) < maps_in(spans, n),
    decreases n,
{
    if i < n - 1 {
        lemma_maps_in(spans, i, n - 1);
    }
}

/// The one `tmap` line for the map at byte `at` of parameter `p`, as its index and its words. For a
/// map in a struct, the line names the struct and the byte; for a map that is itself the parameter,
/// the line has the parameter's name and no struct. `None` when there is no such line, or more than
/// one.
fn line_at(c: &KernelLines, p: usize, at: u32) -> (r: Option<(usize, Vec<(usize, usize)>)>)
    requires
        p < c.params@.len(),
    ensures
        r matches Some(x) ==> x.0 < c.family@.len() && places(x.1@) == words(c.v(), x.0 as int)
            && inside(c.v(), x.1@),
{
    let mut found: Option<(usize, Vec<(usize, usize)>)> = None;
    let mut j: usize = 0;
    while j < c.family.len()
        invariant
            j <= c.family@.len() && p < c.params@.len(),
            found matches Some(x) ==> x.0 < c.family@.len() && places(x.1@) == words(
                c.v(),
                x.0 as int,
            ) && inside(c.v(), x.1@),
        decreases c.family@.len() - j,
    {
        let f = words_of(c, j)?;
        if f.len() >= 5 && is_word(c.b, f[0], Word::Tmap) {
            let n = f.len();
            let there = if is_word(c.b, f[n - 4], Word::In) {
                field_is_param_name(c, f[n - 3], p) && number(
                    c.b,
                    f[n - 2].0,
                    f[n - 2].1,
                    u32::MAX as u64,
                ) == Some(at as u64)
            } else {
                at == 0 && field_is_param_name(c, f[1], p)
            };
            if there {
                if found.is_some() {
                    return None;
                }
                found = Some((j, f));
            }
        }
        j += 1;
    }
    found
}

/// How many `tmap` lines there are; `None` when a line's span is not inside the manifest.
fn count_lines(c: &KernelLines) -> (r: Option<usize>) {
    let mut n: usize = 0;
    let mut j: usize = 0;
    while j < c.family.len()
        invariant
            j <= c.family@.len() && n <= j,
        decreases c.family@.len() - j,
    {
        let f = words_of(c, j)?;
        if f.len() > 0 && is_word(c.b, f[0], Word::Tmap) {
            n += 1;
        }
        j += 1;
    }
    Some(n)
}

/// Of the first `n` runs, each that holds a map has its own map in `maps`, with its sizes in
/// `steps`, as the manifest describes it.
spec fn runs_read(
    c: KernelLinesView,
    spans: Seq<ByteRun>,
    n: int,
    p: int,
    steps: Seq<SizeExpr>,
    maps: Seq<Map>,
) -> bool {
    &&& maps.len() == maps_in(spans, n)
    &&& forall|k: int|
        0 <= k < n && (#[trigger] spans[k]).run is Map ==> map_read(
            c,
            steps,
            maps[maps_in(spans, k) as int],
            p,
            spans[k].at as int,
        )
}

/// Appending map `new.1`, which line `j` describes by the steps `new.0`, extends `runs_read` to run
/// `i`, which holds that map.
proof fn lemma_map_added(
    c: KernelLinesView,
    spans: Seq<ByteRun>,
    i: int,
    p: int,
    old: (Seq<SizeExpr>, Seq<Map>),
    new: (Seq<SizeExpr>, Map),
    j: int,
)
    requires
        0 <= i < spans.len() && spans[i].run is Map && runs_read(c, spans, i, p, old.0, old.1)
            && grows(old.0, new.0),
        0 <= j < c.family.len() && map_says(c, j, new.0, new.1, p, spans[i].at as int),
    ensures
        runs_read(c, spans, i + 1, p, new.0, old.1.push(new.1)),
{
    let maps = old.1.push(new.1);
    assert forall|k: int| 0 <= k < i + 1 && (#[trigger] spans[k]).run is Map implies map_read(
        c,
        new.0,
        maps[maps_in(spans, k) as int],
        p,
        spans[k].at as int,
    ) by {
        if k < i {
            lemma_maps_in(spans, k, i);
            let m = old.1[maps_in(spans, k) as int];
            assert(maps[maps_in(spans, k) as int] == m);
            let j0 = choose|j0: int|
                0 <= j0 < c.family.len() && #[trigger] map_says(
                    c,
                    j0,
                    old.0,
                    m,
                    p,
                    spans[k].at as int,
                );
            lemma_map_more(c, j0, old.0, new.0, m, p, spans[k].at as int);
        } else {
            assert(map_says(c, j, new.0, maps[maps_in(spans, k) as int], p, spans[k].at as int));
        }
    }
}

/// `v` with its maps from the manifest. `None` when a map has no line, more than one or a malformed
/// one, or when `v` already has maps or steps.
fn with_its_maps(c: &KernelLines, v: &ByValue) -> (r: Option<ByValue>)
    requires
        c.says@.len() == c.params@.len(),
    ensures
        r matches Some(x) ==> maps_said(c.v(), x) && without_maps(by_value_view(x))
            == by_value_view(*v),
{
    if v.param as usize >= c.params.len() || v.steps.len() != 0 || v.maps.len() != 0 {
        return None;
    }
    let ghost spans = v.fields.spans@;
    let p = v.param as usize;
    let mut steps: Vec<SizeExpr> = Vec::new();
    let mut maps: Vec<Map> = Vec::new();
    let mut i: usize = 0;
    while i < v.fields.spans.len()
        invariant
            i <= spans.len() && spans == v.fields.spans@ && c.says@.len() == c.params@.len() && p
                == v.param && p < c.params@.len(),
            runs_read(c.v(), spans, i as int, p as int, steps@, maps@),
        decreases spans.len() - i,
    {
        let s = v.fields.spans[i];
        if matches!(s.run, Holds::Map) {
            let ghost (steps0, maps0) = (steps@, maps@);
            let line = line_at(c, p, s.at)?;
            let m = map_of_line(c, line.1.as_slice(), Ghost(line.0 as int), p, s.at, &mut steps)?;
            maps.push(m);
            proof {
                lemma_map_added(
                    c.v(),
                    spans,
                    i as int,
                    p as int,
                    (steps0, maps0),
                    (steps@, m),
                    line.0 as int,
                );
                assert(maps@ =~= maps0.push(m));
            }
        }
        i += 1;
    }
    let fields = StructBytes {
        bytes: v.fields.bytes,
        spans: slice_to_vec(v.fields.spans.as_slice()),
    };
    let x = ByValue { param: v.param, fields, steps, maps };
    proof {
        assert(by_value_view(*v).steps =~= Seq::empty() && by_value_view(*v).maps =~= Seq::empty());
    }
    Some(x)
}

/// **The parameters `by_value` of a kernel, with their maps from its manifest**; nothing else of
/// them changes.
///
/// # Errors
/// The index of a parameter with a map whose line is missing, repeated or malformed, or the number
/// of the kernel's parameters when a `tmap` line belongs to no map.
pub fn with_maps(c: &KernelLines, by_value: &[ByValue]) -> (r: Result<Vec<ByValue>, usize>)
    requires
        c.says@.len() == c.params@.len(),
    ensures
        r matches Ok(x) ==> {
            &&& all_without_maps(layout_view(x@)) == layout_view(by_value@)
            &&& forall|i: int| 0 <= i < x@.len() ==> maps_said(c.v(), #[trigger] x@[i])
        },
{
    let mut out: Vec<ByValue> = Vec::new();
    let mut maps: usize = 0;
    let mut i: usize = 0;
    while i < by_value.len()
        invariant
            i <= by_value@.len() && out@.len() == i && c.says@.len() == c.params@.len(),
            forall|k: int|
                0 <= k < i ==> maps_said(c.v(), #[trigger] out@[k]) && without_maps(
                    by_value_view(out@[k]),
                ) == by_value_view(by_value@[k]),
        decreases by_value@.len() - i,
    {
        let Some(x) = with_its_maps(c, &by_value[i]) else {
            return Err(by_value[i].param as usize);
        };
        maps =
        match maps.checked_add(x.maps.len()) {
            Some(n) => n,
            None => return Err(c.params.len()),
        };
        out.push(x);
        i += 1;
    }
    if count_lines(c) != Some(maps) {
        return Err(c.params.len());
    }
    assert(all_without_maps(layout_view(out@)) =~= layout_view(by_value@));
    Ok(out)
}

} // verus!
