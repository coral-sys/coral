//! Number formats and lists of them. A [`CodecSpec`] says how the bytes of a view's cells decode
//! into one element.
use coral_graph_ir::plugin::list::{Cons, IdList, Named};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use crate::data::RealData;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, word_width};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::pow2;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// What a format's cells hold, as data a tester and the engine read.
pub enum NumberFormat {
    /// One integer word, decoded as the core decodes it. Its bounds are proved.
    Word(WordKindData),
    /// A floating-point number. Its sizes are bounded by nothing here; a kernel is tested at some.
    Float {
        /// Bits of one code.
        bits: u32,
        /// The largest finite value.
        largest: RealData,
    },
}

/// **What a scale does**: the exact product of two numbers, and no number if either is none, even
/// beside a 0 (MX section 5.1 for a NaN scale).
// verus-lint: allow(no-new-open-spec): what a scale does to a code; examples and readers unfold it
pub open spec fn scalar_mul(a: Scalar, b: Scalar) -> Scalar {
    match (a, b) {
        (Scalar::Finite(x), Scalar::Finite(y)) => Scalar::Finite(x * y),
        _ => Scalar::NonFinite,
    }
}

/// Cell `e` of `bytes`, cut into cells of `n` bytes.
// verus-lint: allow(no-new-open-spec): one range of the bytes
pub open spec fn cell_at(bytes: Seq<u8>, n: nat, e: int) -> Seq<u8> {
    bytes.subrange(n * e, n * e + n)
}

/// `bytes` is whole cells of `n` bytes, and `read` finds a finite number in each.
#[verifier::opaque]
pub open spec fn cells_finite(bytes: Seq<u8>, n: nat, read: spec_fn(Seq<u8>) -> Scalar) -> bool {
    &&& n > 0
    &&& bytes.len() == n * (bytes.len() as int / n as int)
    &&& forall|e: int|
        0 <= e < bytes.len() as int / n as int ==> read(#[trigger] cell_at(bytes, n, e)) is Finite
}

/// `x` is a number of at most `2^exp` in magnitude.
// verus-lint: allow(no-new-open-spec): the two sides of one bound, which the claim about a weight reads as stated
pub open spec fn within(x: Scalar, exp: nat) -> bool {
    x matches Scalar::Finite(v) && -(pow2(exp) as real) <= v <= pow2(exp) as real
}

/// `bytes` is whole cells of `n` bytes, and `read` finds a number of at most `2^exp` in magnitude
/// in each.
#[verifier::opaque]
pub open spec fn cells_within(
    bytes: Seq<u8>,
    n: nat,
    read: spec_fn(Seq<u8>) -> Scalar,
    exp: nat,
) -> bool {
    &&& n > 0
    &&& bytes.len() == n * (bytes.len() as int / n as int)
    &&& forall|e: int|
        0 <= e < bytes.len() as int / n as int ==> within(
            read(#[trigger] cell_at(bytes, n, e)),
            exp,
        )
}

/// The bytes of cell 1 of `w0` and `w1` are `n` and `m`; both have the same cell 0 and no third.
// verus-lint: allow(no-new-open-spec): the widths of two cells, compared
pub open spec fn one_code(w0: Seq<nat>, w1: Seq<nat>, n: nat, m: nat) -> bool {
    n > 0 && m > 0 && w0.len() == 2 && w1 == seq![w0[0], m] && w0[1] == n
}

/// **The scales `to` say what the scales `from` say.** There are as many, in the same order, and
/// beside every code each gives the same element: the same number, and no number exactly where
/// there was none. `a` reads a code with one of `from` (`n` bytes), `b` with one of `to` (`m`
/// bytes).
#[verifier::opaque]
pub open spec fn scales_same(
    from: Seq<u8>,
    to: Seq<u8>,
    n: nat,
    m: nat,
    a: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
    b: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
) -> bool {
    let count = from.len() as int / n as int;
    &&& n > 0 && from.len() == n * count && to.len() == m * count
    &&& forall|c: Seq<u8>, e: int|
        0 <= e < count ==> #[trigger] b(c, cell_at(to, m, e)) == a(c, cell_at(from, n, e))
}

/// Readers that agree everywhere with `a` and `b` find the same scales.
pub proof fn lemma_scales_read(
    x: (Seq<u8>, Seq<u8>, nat, nat),
    a: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
    b: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
    a2: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
    b2: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
)
    requires
        scales_same(x.0, x.1, x.2, x.3, a, b),
        forall|c: Seq<u8>, s: Seq<u8>| #[trigger] a2(c, s) == a(c, s),
        forall|c: Seq<u8>, s: Seq<u8>| #[trigger] b2(c, s) == b(c, s),
    ensures
        scales_same(x.0, x.1, x.2, x.3, a2, b2),
{
    reveal(scales_same);
    let (from, to, n, m) = x;
    assert forall|c: Seq<u8>, e: int| 0 <= e < from.len() as int / n as int implies #[trigger] b2(
        c,
        cell_at(to, m, e),
    ) == a2(c, cell_at(from, n, e)) by {
        assert(b(c, cell_at(to, m, e)) == a(c, cell_at(from, n, e)));
    }
}

/// `len` bytes are not whole scales of `n` bytes, or as many scales of `m` bytes are more than an
/// array holds.
// verus-lint: allow(no-new-open-spec): two comparisons, when a step on scales may refuse
pub open spec fn no_scales(len: nat, n: nat, m: nat) -> bool {
    len as int % n as int != 0 || m * (len as int / n as int) > usize::MAX
}

/// `x` is a number below `2^128` in magnitude, where f32 ends.
// verus-lint: allow(no-new-open-spec): the two sides of one bound, which the proof of a format's largest product unfolds
pub open spec fn below_f32_end(x: Scalar) -> bool {
    x matches Scalar::Finite(v) && -(pow2(128) as real) < v < pow2(128) as real
}

/// `codes` and `scales` are whole cells of `n` and of `m` bytes, and `read` finds a number below
/// f32's end in every code beside every scale. So a format takes no scale that its own largest code
/// would carry beyond.
#[verifier::opaque]
pub open spec fn pairs_finite(
    codes: Seq<u8>,
    scales: Seq<u8>,
    n: nat,
    m: nat,
    read: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
) -> bool {
    &&& n > 0 && codes.len() == n * (codes.len() as int / n as int)
    &&& m > 0 && scales.len() == m * (scales.len() as int / m as int)
    &&& forall|i: int, e: int|
        0 <= i < codes.len() as int / n as int && 0 <= e < scales.len() as int / m as int
            ==> below_f32_end(#[trigger] read(cell_at(codes, n, i), cell_at(scales, m, e)))
}

/// A reader that agrees everywhere finds the same.
proof fn lemma_pairs_read(
    x: (Seq<u8>, Seq<u8>, nat, nat),
    a: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
    b: spec_fn(Seq<u8>, Seq<u8>) -> Scalar,
)
    requires
        pairs_finite(x.0, x.1, x.2, x.3, a),
        forall|c: Seq<u8>, s: Seq<u8>| #[trigger] b(c, s) == a(c, s),
    ensures
        pairs_finite(x.0, x.1, x.2, x.3, b),
{
    reveal(pairs_finite);
    let (codes, scales, n, m) = x;
    assert forall|i: int, e: int|
        0 <= i < codes.len() as int / n as int && 0 <= e < scales.len() as int
            / m as int implies below_f32_end(
        #[trigger] b(cell_at(codes, n, i), cell_at(scales, m, e)),
    ) by {
        assert(below_f32_end(a(cell_at(codes, n, i), cell_at(scales, m, e))));
    }
}

/// What a format of codes and scales says of an array of each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pairs {
    /// Every code beside every scale is a finite number that the kernels' arithmetic can hold.
    Yes,
    /// Some code is no number, or the codes are not whole cells.
    Code,
    /// This scale, the first such, is no number, or so large that a product may leave the kernels'
    /// arithmetic.
    Scale(usize),
    /// The format has no such check, or the scales are not whole cells.
    Unsupported,
}

/// The words again: `loaded_exec` of a format whose arrays stand on a device as they are stored.
pub fn as_stored(w: &[u64]) -> (r: Vec<u64>)
    ensures
        attr_words(r@) == attr_words(w@),
{
    slice_to_vec(w)
}

/// What a format says of the size of an array's elements.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Within {
    /// Every element is a number of at most the asked magnitude.
    Yes,
    /// This element, the first such, is larger, an infinity or a NaN.
    Above(usize),
    /// The format has no such check, or none for this size, or the bytes are not whole elements.
    Unsupported,
}

/// What a format says of an array of its elements.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Finite {
    /// Every element is a finite number.
    Yes,
    /// Some element is an infinity or a NaN, or the bytes are not whole elements.
    No,
    /// The format has no such check.
    Unsupported,
}

/// One number format. `w` is the row's words.
pub trait CodecSpec: Named {
    /// The digest of the text of `decode` and every spec function it calls. `cargo coral meanings`
    /// computes it, and a test refuses a format whose text changed while its digest did not.
    fn meaning_exec() -> [u8; 32];

    /// The words describe a format.
    spec fn wf(w: Seq<nat>) -> bool;

    /// What its cells hold.
    spec fn format(w: Seq<nat>) -> NumberFormat;

    /// `format`, executable.
    fn format_exec(w: &[u64]) -> (f: NumberFormat)
        ensures
            f == Self::format(attr_words(w@)),
    ;

    /// The bytes of each cell one element is decoded from: one entry for a plain format, a value
    /// and its scale for a scaled one. A view over this format has exactly these cells.
    spec fn cells(w: Seq<nat>) -> Seq<nat>;

    /// `cells`, executable.
    fn cells_exec(w: &[u64]) -> (c: Vec<u64>)
        ensures
            attr_words(c@) == Self::cells(attr_words(w@)),
    ;

    /// The element at `lane` of the cells' bytes.
    spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar;

    /// An integer format has one cell, which holds one word and decodes as the core's words do.
    proof fn lemma_word(w: Seq<nat>)
        requires
            Self::format(w) is Word,
        ensures
            Self::cells(w) == seq![word_width(Self::format(w)->Word_0.den())],
            forall|b: Seq<u8>|
                b.len() == word_width(Self::format(w)->Word_0.den()) ==> #[trigger] Self::decode(
                    w,
                    0,
                    seq![b],
                ) == Scalar::Finite(decode_word(Self::format(w)->Word_0.den(), b) as real),
    ;

    /// A floating-point format reads, at lane 0, cells of its own widths both as a number that is
    /// not finite (an infinity or a NaN) and as a finite one. So its cells are real cells of the
    /// format, and an integer format, whose every reading is finite, cannot be declared
    /// floating-point and escape its proof.
    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>))
        requires
            Self::wf(w),
            Self::format(w) is Float,
        ensures
            at.0.map_values(|c: Seq<u8>| c.len()) == Self::cells(w),
            at.1.map_values(|c: Seq<u8>| c.len()) == Self::cells(w),
            Self::decode(w, 0, at.0) is NonFinite,
            Self::decode(w, 0, at.1) is Finite,
    ;

    /// **The words of the form in which an array of this format stands on a device**: `w`, but for
    /// a form that only files have. The row of a weight names the stored form, and a view names
    /// this one.
    spec fn loaded(w: Seq<nat>) -> Seq<nat>;

    /// `loaded`, executable. The loaded form is its own loaded form, so a view never names one that
    /// only files have.
    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>)
        ensures
            attr_words(r@) == Self::loaded(attr_words(w@)),
            Self::loaded(Self::loaded(attr_words(w@))) == Self::loaded(attr_words(w@)),
    ;

    /// The scales that the loaded form has for the stored scales `bytes`; the codes stay as they
    /// are. `None`: the loaded form is the stored one, so no byte changes, or `bytes` are not whole
    /// scales, or the new ones are more than fit. A format whose loaded form is another has to have
    /// the step: it cannot name one that says something else.
    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>)
        ensures
            r matches Some(v) ==> {
                let (w0, w1) = (attr_words(w@), Self::loaded(attr_words(w@)));
                let (n, m) = (Self::cells(w0)[1], Self::cells(w1)[1]);
                &&& w1 != w0 && one_code(Self::cells(w0), Self::cells(w1), n, m)
                &&& scales_same(
                    bytes@,
                    v@,
                    n,
                    m,
                    |c: Seq<u8>, s: Seq<u8>| Self::decode(w0, 0, seq![c, s]),
                    |c: Seq<u8>, s: Seq<u8>| Self::decode(w1, 0, seq![c, s]),
                )
            },
            r is None ==> Self::loaded(attr_words(w@)) == attr_words(w@) || no_scales(
                bytes@.len(),
                Self::cells(attr_words(w@))[1],
                Self::cells(Self::loaded(attr_words(w@)))[1],
            ),
    ;

    /// `wf`, decided. It may refuse more.
    fn check(w: &[u64]) -> (ok: bool)
        ensures
            ok ==> Self::wf(attr_words(w@)),
    ;

    /// Whether `bytes` is whole elements of this format, one cell each, and every one is a finite
    /// number: a stored weight has a value only then. A format whose element is a value and a scale
    /// answers `Unsupported`: its cells do not lie one after another, so its weights need a check
    /// of their own. So does a format with several elements in one cell: `Yes` speaks of lane 0
    /// only. `No` is said of nothing else: whoever lists the finite codes of a format by it leaves
    /// none out.
    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite)
        ensures
            r is Yes ==> Self::cells(attr_words(w@)).len() == 1 && cells_finite(
                bytes@,
                Self::cells(attr_words(w@))[0],
                |c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c]),
            ),
            r is No ==> !(Self::cells(attr_words(w@)).len() == 1 && cells_finite(
                bytes@,
                Self::cells(attr_words(w@))[0],
                |c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c]),
            )),
    ;

    /// Whether `bytes` is whole elements of this format, one cell each, none above `2^exp` in
    /// magnitude. A format that has no such check answers `Unsupported`, so a weight that must be
    /// bounded is refused in it.
    fn first_above(w: &[u64], bytes: &[u8], exp: u32) -> (r: Within)
        ensures
            r is Yes ==> Self::cells(attr_words(w@)).len() == 1 && cells_within(
                bytes@,
                Self::cells(attr_words(w@))[0],
                |c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c]),
                exp as nat,
            ),
    {
        Within::Unsupported
    }

    /// Whether every one of `codes` beside every one of `scales` is a number below f32's end: what
    /// a weight stored in two arrays is taken for. A format that has no such check answers
    /// `Unsupported`, and a weight in it is refused.
    fn pairs(w: &[u64], codes: &[u8], scales: &[u8]) -> (r: Pairs)
        ensures
            r is Yes ==> Self::cells(attr_words(w@)).len() == 2 && pairs_finite(
                codes@,
                scales@,
                Self::cells(attr_words(w@))[0],
                Self::cells(attr_words(w@))[1],
                |c: Seq<u8>, s: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c, s]),
            ),
    {
        Pairs::Unsupported
    }
}

/// The formats a root links: `()` and `Cons<A, T>`.
pub trait CodecList: IdList {
    /// Entry `i`'s `wf`; false outside the list.
    spec fn wf_at(i: int, w: Seq<nat>) -> bool;

    /// Entry `i`'s `format`; `None` outside the list.
    spec fn format_at(i: int, w: Seq<nat>) -> Option<NumberFormat>;

    /// Entry `i`'s `format`, executable.
    fn format_at_exec(i: usize, w: &[u64]) -> (f: Option<NumberFormat>)
        requires
            i < Self::len(),
        ensures
            f == Self::format_at(i as int, attr_words(w@)),
    ;

    /// Entry `i`'s `cells`; none outside the list.
    spec fn cells_at(i: int, w: Seq<nat>) -> Seq<nat>;

    /// Entry `i`'s `cells`, executable.
    fn cells_at_exec(i: usize, w: &[u64]) -> (c: Vec<u64>)
        requires
            i < Self::len(),
        ensures
            attr_words(c@) == Self::cells_at(i as int, attr_words(w@)),
    ;

    /// Entry `i`'s `decode`; not finite outside the list.
    spec fn decode_at(i: int, w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar;

    /// Entry `i`'s `lemma_word`.
    proof fn lemma_word_at(i: int, w: Seq<nat>)
        requires
            Self::format_at(i, w) matches Some(NumberFormat::Word(_)),
        ensures
            Self::cells_at(i, w) == seq![word_width(Self::format_at(i, w)->0->Word_0.den())],
            forall|b: Seq<u8>|
                b.len() == word_width(Self::format_at(i, w)->0->Word_0.den())
                    ==> #[trigger] Self::decode_at(i, w, 0, seq![b]) == Scalar::Finite(
                    decode_word(Self::format_at(i, w)->0->Word_0.den(), b) as real,
                ),
    ;

    /// Entry `i`'s `lemma_float`.
    proof fn lemma_float_at(i: int, w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>))
        requires
            Self::wf_at(i, w),
            Self::format_at(i, w) matches Some(NumberFormat::Float { .. }),
        ensures
            at.0.map_values(|c: Seq<u8>| c.len()) == Self::cells_at(i, w),
            at.1.map_values(|c: Seq<u8>| c.len()) == Self::cells_at(i, w),
            Self::decode_at(i, w, 0, at.0) is NonFinite,
            Self::decode_at(i, w, 0, at.1) is Finite,
    ;

    /// Entry `i`'s meaning digest.
    fn meaning_at_exec(i: usize) -> [u8; 32]
        requires
            i < Self::len(),
    ;

    /// Entry `i`'s `loaded`; the words themselves outside the list.
    spec fn loaded_at(i: int, w: Seq<nat>) -> Seq<nat>;

    /// Entry `i`'s `loaded_exec`.
    fn loaded_at_exec(i: usize, w: &[u64]) -> (r: Vec<u64>)
        requires
            i < Self::len(),
        ensures
            attr_words(r@) == Self::loaded_at(i as int, attr_words(w@)),
            Self::loaded_at(i as int, Self::loaded_at(i as int, attr_words(w@))) == Self::loaded_at(
                i as int,
                attr_words(w@),
            ),
    ;

    /// Entry `i`'s `loaded_scales`.
    fn loaded_scales_at(i: usize, w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>)
        requires
            i < Self::len(),
        ensures
            r matches Some(v) ==> {
                let (w0, w1) = (attr_words(w@), Self::loaded_at(i as int, attr_words(w@)));
                let (n, m) = (Self::cells_at(i as int, w0)[1], Self::cells_at(i as int, w1)[1]);
                &&& w1 != w0 && one_code(
                    Self::cells_at(i as int, w0),
                    Self::cells_at(i as int, w1),
                    n,
                    m,
                )
                &&& scales_same(
                    bytes@,
                    v@,
                    n,
                    m,
                    |c: Seq<u8>, s: Seq<u8>| Self::decode_at(i as int, w0, 0, seq![c, s]),
                    |c: Seq<u8>, s: Seq<u8>| Self::decode_at(i as int, w1, 0, seq![c, s]),
                )
            },
            r is None ==> Self::loaded_at(i as int, attr_words(w@)) == attr_words(w@) || no_scales(
                bytes@.len(),
                Self::cells_at(i as int, attr_words(w@))[1],
                Self::cells_at(i as int, Self::loaded_at(i as int, attr_words(w@)))[1],
            ),
    ;

    /// Entry `i`'s `check`.
    fn check_at(i: usize, w: &[u64]) -> (ok: bool)
        requires
            i < Self::len(),
        ensures
            ok ==> Self::wf_at(i as int, attr_words(w@)),
    ;

    /// Entry `i`'s `all_finite`.
    fn all_finite_at(i: usize, w: &[u64], bytes: &[u8]) -> (r: Finite)
        requires
            i < Self::len(),
        ensures
            r is Yes ==> Self::cells_at(i as int, attr_words(w@)).len() == 1 && cells_finite(
                bytes@,
                Self::cells_at(i as int, attr_words(w@))[0],
                |c: Seq<u8>| Self::decode_at(i as int, attr_words(w@), 0, seq![c]),
            ),
            r is No ==> !(Self::cells_at(i as int, attr_words(w@)).len() == 1 && cells_finite(
                bytes@,
                Self::cells_at(i as int, attr_words(w@))[0],
                |c: Seq<u8>| Self::decode_at(i as int, attr_words(w@), 0, seq![c]),
            )),
    ;

    /// Entry `i`'s `pairs`.
    fn pairs_at(i: usize, w: &[u64], codes: &[u8], scales: &[u8]) -> (r: Pairs)
        requires
            i < Self::len(),
        ensures
            r is Yes ==> Self::cells_at(i as int, attr_words(w@)).len() == 2 && pairs_finite(
                codes@,
                scales@,
                Self::cells_at(i as int, attr_words(w@))[0],
                Self::cells_at(i as int, attr_words(w@))[1],
                |c: Seq<u8>, s: Seq<u8>| Self::decode_at(i as int, attr_words(w@), 0, seq![c, s]),
            ),
    ;

    /// Entry `i`'s `first_above`.
    fn first_above_at(i: usize, w: &[u64], bytes: &[u8], exp: u32) -> (r: Within)
        requires
            i < Self::len(),
        ensures
            r is Yes ==> Self::cells_at(i as int, attr_words(w@)).len() == 1 && cells_within(
                bytes@,
                Self::cells_at(i as int, attr_words(w@))[0],
                |c: Seq<u8>| Self::decode_at(i as int, attr_words(w@), 0, seq![c]),
                exp as nat,
            ),
    ;
}

impl CodecList for () {
    open spec fn wf_at(i: int, w: Seq<nat>) -> bool {
        false
    }

    open spec fn format_at(i: int, w: Seq<nat>) -> Option<NumberFormat> {
        None
    }

    fn format_at_exec(i: usize, w: &[u64]) -> (f: Option<NumberFormat>) {
        None
    }

    open spec fn cells_at(i: int, w: Seq<nat>) -> Seq<nat> {
        Seq::empty()
    }

    fn cells_at_exec(i: usize, w: &[u64]) -> (c: Vec<u64>) {
        Vec::new()
    }

    open spec fn decode_at(i: int, w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        Scalar::NonFinite
    }

    proof fn lemma_word_at(i: int, w: Seq<nat>) {
    }

    proof fn lemma_float_at(i: int, w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        (Seq::empty(), Seq::empty())
    }

    fn meaning_at_exec(i: usize) -> [u8; 32] {
        [0;32]
    }

    open spec fn loaded_at(i: int, w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_at_exec(i: usize, w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales_at(i: usize, w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check_at(i: usize, w: &[u64]) -> (ok: bool) {
        false
    }

    fn all_finite_at(i: usize, w: &[u64], bytes: &[u8]) -> (r: Finite) {
        Finite::Unsupported
    }

    fn pairs_at(i: usize, w: &[u64], codes: &[u8], scales: &[u8]) -> (r: Pairs) {
        Pairs::Unsupported
    }

    fn first_above_at(i: usize, w: &[u64], bytes: &[u8], exp: u32) -> (r: Within) {
        Within::Unsupported
    }
}

impl<A: CodecSpec, T: CodecList> CodecList for Cons<A, T> {
    open spec fn wf_at(i: int, w: Seq<nat>) -> bool {
        if i == 0 {
            A::wf(w)
        } else {
            T::wf_at(i - 1, w)
        }
    }

    open spec fn format_at(i: int, w: Seq<nat>) -> Option<NumberFormat> {
        if i == 0 {
            Some(A::format(w))
        } else {
            T::format_at(i - 1, w)
        }
    }

    fn format_at_exec(i: usize, w: &[u64]) -> (f: Option<NumberFormat>) {
        if i == 0 {
            Some(A::format_exec(w))
        } else {
            T::format_at_exec(i - 1, w)
        }
    }

    open spec fn cells_at(i: int, w: Seq<nat>) -> Seq<nat> {
        if i == 0 {
            A::cells(w)
        } else {
            T::cells_at(i - 1, w)
        }
    }

    fn cells_at_exec(i: usize, w: &[u64]) -> (c: Vec<u64>) {
        if i == 0 {
            A::cells_exec(w)
        } else {
            T::cells_at_exec(i - 1, w)
        }
    }

    open spec fn decode_at(i: int, w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if i == 0 {
            A::decode(w, lane, cells)
        } else {
            T::decode_at(i - 1, w, lane, cells)
        }
    }

    proof fn lemma_word_at(i: int, w: Seq<nat>) {
        if i == 0 {
            A::lemma_word(w);
            assert forall|b: Seq<u8>|
                b.len() == word_width(
                    Self::format_at(i, w)->0->Word_0.den(),
                ) implies #[trigger] Self::decode_at(i, w, 0, seq![b]) == Scalar::Finite(
                decode_word(Self::format_at(i, w)->0->Word_0.den(), b) as real,
            ) by {
                assert(Self::decode_at(i, w, 0, seq![b]) == A::decode(w, 0, seq![b]));
            }
        } else {
            T::lemma_word_at(i - 1, w);
            assert forall|b: Seq<u8>|
                b.len() == word_width(
                    Self::format_at(i, w)->0->Word_0.den(),
                ) implies #[trigger] Self::decode_at(i, w, 0, seq![b]) == Scalar::Finite(
                decode_word(Self::format_at(i, w)->0->Word_0.den(), b) as real,
            ) by {
                assert(Self::decode_at(i, w, 0, seq![b]) == T::decode_at(i - 1, w, 0, seq![b]));
            }
        }
    }

    proof fn lemma_float_at(i: int, w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        if i == 0 {
            A::lemma_float(w)
        } else {
            T::lemma_float_at(i - 1, w)
        }
    }

    fn meaning_at_exec(i: usize) -> [u8; 32] {
        if i == 0 {
            A::meaning_exec()
        } else {
            T::meaning_at_exec(i - 1)
        }
    }

    open spec fn loaded_at(i: int, w: Seq<nat>) -> Seq<nat> {
        if i == 0 {
            A::loaded(w)
        } else {
            T::loaded_at(i - 1, w)
        }
    }

    fn loaded_at_exec(i: usize, w: &[u64]) -> (r: Vec<u64>) {
        if i == 0 {
            A::loaded_exec(w)
        } else {
            T::loaded_at_exec(i - 1, w)
        }
    }

    fn loaded_scales_at(i: usize, w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        let r = if i == 0 {
            A::loaded_scales(w, bytes)
        } else {
            T::loaded_scales_at(i - 1, w, bytes)
        };
        proof {
            if r is Some {
                let j = i as int;
                let (w0, w1) = (attr_words(w@), Self::loaded_at(j, attr_words(w@)));
                let x = (bytes@, r->Some_0@, Self::cells_at(j, w0)[1], Self::cells_at(j, w1)[1]);
                let a = |c: Seq<u8>, s: Seq<u8>| Self::decode_at(i as int, w0, 0, seq![c, s]);
                let b = |c: Seq<u8>, s: Seq<u8>| Self::decode_at(i as int, w1, 0, seq![c, s]);
                if i == 0 {
                    let from = |c: Seq<u8>, s: Seq<u8>| A::decode(w0, 0, seq![c, s]);
                    lemma_scales_read(
                        x,
                        from,
                        |c: Seq<u8>, s: Seq<u8>| A::decode(w1, 0, seq![c, s]),
                        a,
                        b,
                    );
                } else {
                    let from = |c: Seq<u8>, s: Seq<u8>|
                        T::decode_at((i - 1) as int, w0, 0, seq![c, s]);
                    lemma_scales_read(
                        x,
                        from,
                        |c: Seq<u8>, s: Seq<u8>| T::decode_at((i - 1) as int, w1, 0, seq![c, s]),
                        a,
                        b,
                    );
                }
            }
        }
        r
    }

    fn check_at(i: usize, w: &[u64]) -> (ok: bool) {
        if i == 0 {
            A::check(w)
        } else {
            T::check_at(i - 1, w)
        }
    }

    fn all_finite_at(i: usize, w: &[u64], bytes: &[u8]) -> (r: Finite) {
        let r = if i == 0 {
            A::all_finite(w, bytes)
        } else {
            T::all_finite_at(i - 1, w, bytes)
        };
        proof {
            reveal(cells_finite);
        }
        r
    }

    fn pairs_at(i: usize, w: &[u64], codes: &[u8], scales: &[u8]) -> (r: Pairs) {
        let r = if i == 0 {
            A::pairs(w, codes, scales)
        } else {
            T::pairs_at(i - 1, w, codes, scales)
        };
        proof {
            if r is Yes {
                let v = attr_words(w@);
                let x = (
                    codes@,
                    scales@,
                    Self::cells_at(i as int, v)[0],
                    Self::cells_at(i as int, v)[1],
                );
                let b = |c: Seq<u8>, s: Seq<u8>| Self::decode_at(i as int, v, 0, seq![c, s]);
                if i == 0 {
                    lemma_pairs_read(x, |c: Seq<u8>, s: Seq<u8>| A::decode(v, 0, seq![c, s]), b);
                } else {
                    lemma_pairs_read(
                        x,
                        |c: Seq<u8>, s: Seq<u8>| T::decode_at((i - 1) as int, v, 0, seq![c, s]),
                        b,
                    );
                }
            }
        }
        r
    }

    fn first_above_at(i: usize, w: &[u64], bytes: &[u8], exp: u32) -> (r: Within) {
        let r = if i == 0 {
            A::first_above(w, bytes, exp)
        } else {
            T::first_above_at(i - 1, w, bytes, exp)
        };
        proof {
            reveal(cells_within);
        }
        r
    }
}

} // verus!
