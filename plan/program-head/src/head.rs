//! **The head of a program's text, written from the program's data** ([`check_head`]). A text says
//! in its first lines what its program takes and gives (`std/lowerings/stablehlo/src/head.rs`).
//! Here the lines are written once more, from the data that somebody gave beside the text, and
//! compared with the text's first bytes. So no reader of the lines is believed: whoever read them,
//! the text begins with just what the data say, and no two data give one head
//! (`theorem_one_text_one_data`).
//!
//! Each writer here is a function of what it writes and of the text that follows (`rest`).
use coral_collections::same::same_bytes;
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire, ProgramWire,
};
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// `// coral program 1`, a new line, `// mesh `
const OPENS: [u8; 27] = [
    0x2f,
    0x2f,
    0x20,
    0x63,
    0x6f,
    0x72,
    0x61,
    0x6c,
    0x20,
    0x70,
    0x72,
    0x6f,
    0x67,
    0x72,
    0x61,
    0x6d,
    0x20,
    0x31,
    0x0a,
    0x2f,
    0x2f,
    0x20,
    0x6d,
    0x65,
    0x73,
    0x68,
    0x20,
];

/// `// takes slot `
const TAKES: [u8; 14] = [
    0x2f,
    0x2f,
    0x20,
    0x74,
    0x61,
    0x6b,
    0x65,
    0x73,
    0x20,
    0x73,
    0x6c,
    0x6f,
    0x74,
    0x20,
];

/// `// gives `
const GIVES: [u8; 9] = [0x2f, 0x2f, 0x20, 0x67, 0x69, 0x76, 0x65, 0x73, 0x20];

/// `// end of head`, a new line
const ENDS: [u8; 15] = [
    0x2f,
    0x2f,
    0x20,
    0x65,
    0x6e,
    0x64,
    0x20,
    0x6f,
    0x66,
    0x20,
    0x68,
    0x65,
    0x61,
    0x64,
    0x0a,
];

/// `in place of `
const IN_PLACE: [u8; 12] = [0x69, 0x6e, 0x20, 0x70, 0x6c, 0x61, 0x63, 0x65, 0x20, 0x6f, 0x66, 0x20];

/// `slot `
const SLOT: [u8; 5] = [0x73, 0x6c, 0x6f, 0x74, 0x20];

/// `on `
const ON: [u8; 3] = [0x6f, 0x6e, 0x20];

/// `whole`
const WHOLE: [u8; 5] = [0x77, 0x68, 0x6f, 0x6c, 0x65];

/// `cut `
const CUT: [u8; 4] = [0x63, 0x75, 0x74, 0x20];

/// ` into `
const INTO: [u8; 6] = [0x20, 0x69, 0x6e, 0x74, 0x6f, 0x20];

/// ` donated`
const DONATED: [u8; 8] = [0x20, 0x64, 0x6f, 0x6e, 0x61, 0x74, 0x65, 0x64];

/// ` [`
const SHAPE: [u8; 2] = [0x20, 0x5b];

/// `] `
const SHAPE_ENDS: [u8; 2] = [0x5d, 0x20];

/// `, `
const NEXT: [u8; 2] = [0x2c, 0x20];

/// What is said of a value: the elements' format, the lengths, and where it lies.
pub ghost struct ArraySaid {
    /// The format.
    pub element: ElementWire,
    /// The lengths.
    pub shape: Seq<u64>,
    /// The chips.
    pub place: ProgramPlaceWire,
}

/// What is said of an argument.
pub ghost struct TakesSaid {
    /// The launch's pointer slot.
    pub slot: u32,
    /// The array.
    pub array: ArraySaid,
    /// Whether the program takes it for good.
    pub donated: bool,
}

/// What is said of a result.
pub ghost struct GivesSaid {
    /// Where it lies.
    pub into: ProgramResultWire,
    /// The array.
    pub array: ArraySaid,
}

/// **All that a head says**: the number of chips, the arguments and the results, in the program's
/// order.
pub ghost struct HeadSaid {
    /// The chips.
    pub mesh: u32,
    /// The arguments.
    pub takes: Seq<TakesSaid>,
    /// The results.
    pub gives: Seq<GivesSaid>,
}

spec fn array_said(a: ProgramArrayWire) -> ArraySaid {
    ArraySaid { element: a.element, shape: a.shape@, place: a.place }
}

spec fn takes_said(t: ProgramTakesWire) -> TakesSaid {
    TakesSaid { slot: t.slot, array: array_said(t.array), donated: t.donated }
}

spec fn gives_said(g: ProgramGivesWire) -> GivesSaid {
    GivesSaid { into: g.into, array: array_said(g.array) }
}

/// What the data `wire` say, but for the digest of the text.
pub closed spec fn said_by(wire: ProgramWire) -> HeadSaid {
    HeadSaid {
        mesh: wire.mesh,
        takes: Seq::new(wire.takes@.len(), |i: int| takes_said(wire.takes@[i])),
        gives: Seq::new(wire.gives@.len(), |i: int| gives_said(wire.gives@[i])),
    }
}

/// `n` in decimal digits, the highest first.
spec fn number(n: nat) -> Seq<u8>
    decreases n,
{
    if n < 10 {
        seq![(48 + n) as u8]
    } else {
        number(n / 10).push((48 + n % 10) as u8)
    }
}

spec fn is_digit(c: u8) -> bool {
    48 <= c <= 57
}

/// The word for a format.
spec fn word(e: ElementWire) -> Seq<u8> {
    match e {
        ElementWire::Bool => seq![0x69u8, 0x31u8],  // i1
        ElementWire::I8 => seq![0x69u8, 0x38u8],  // i8
        ElementWire::I32 => seq![0x69u8, 0x33u8, 0x32u8],  // i32
        ElementWire::I64 => seq![0x69u8, 0x36u8, 0x34u8],  // i64
        ElementWire::U8 => seq![0x75u8, 0x69u8, 0x38u8],  // ui8
        ElementWire::U16 => seq![0x75u8, 0x69u8, 0x31u8, 0x36u8],  // ui16
        ElementWire::U32 => seq![0x75u8, 0x69u8, 0x33u8, 0x32u8],  // ui32
        ElementWire::F8E4M3Fn => seq![
            0x66u8,
            0x38u8,
            0x45u8,
            0x34u8,
            0x4du8,
            0x33u8,
            0x46u8,
            0x4eu8,
        ],  // f8E4M3FN
        ElementWire::Bf16 => seq![0x62u8, 0x66u8, 0x31u8, 0x36u8],  // bf16
        ElementWire::F16 => seq![0x66u8, 0x31u8, 0x36u8],  // f16
        ElementWire::F32 => seq![0x66u8, 0x33u8, 0x32u8],  // f32
    }
}

/// The lengths `s`, of which `first` says whether none stands before them, and `rest`.
spec fn lengths(s: Seq<u64>, first: bool, rest: Seq<u8>) -> Seq<u8>
    decreases s.len(),
{
    if s.len() == 0 {
        rest
    } else {
        let own = number(s[0] as nat) + lengths(s.drop_first(), false, rest);
        if first {
            own
        } else {
            NEXT@ + own
        }
    }
}

spec fn place(p: ProgramPlaceWire, rest: Seq<u8>) -> Seq<u8> {
    match p {
        ProgramPlaceWire::OnChip(chip) => ON@ + (number(chip as nat) + rest),
        ProgramPlaceWire::Whole => WHOLE@ + rest,
        ProgramPlaceWire::Cut { axis, parts } => CUT@ + (number(axis as nat) + (INTO@ + (number(
            parts as nat,
        ) + rest))),
    }
}

spec fn array(a: ArraySaid, rest: Seq<u8>) -> Seq<u8> {
    word(a.element) + (SHAPE@ + lengths(a.shape, true, SHAPE_ENDS@ + place(a.place, rest)))
}

/// The end of an argument's line.
spec fn taken(donated: bool, rest: Seq<u8>) -> Seq<u8> {
    if donated {
        DONATED@ + (seq![10u8] + rest)
    } else {
        seq![10u8] + rest
    }
}

/// The line of an argument.
spec fn argument(t: TakesSaid, rest: Seq<u8>) -> Seq<u8> {
    TAKES@ + (number(t.slot as nat) + (seq![32u8] + array(t.array, taken(t.donated, rest))))
}

/// The lines of the arguments, one each.
spec fn arguments(s: Seq<TakesSaid>, rest: Seq<u8>) -> Seq<u8>
    decreases s.len(),
{
    if s.len() == 0 {
        rest
    } else {
        argument(s[0], arguments(s.drop_first(), rest))
    }
}

/// Where a result lies.
spec fn into(g: ProgramResultWire, rest: Seq<u8>) -> Seq<u8> {
    match g {
        ProgramResultWire::InPlace(argument) => IN_PLACE@ + (number(argument as nat) + rest),
        ProgramResultWire::Fresh(slot) => SLOT@ + (number(slot as nat) + rest),
    }
}

/// The line of a result.
spec fn result(g: GivesSaid, rest: Seq<u8>) -> Seq<u8> {
    GIVES@ + into(g.into, seq![32u8] + array(g.array, seq![10u8] + rest))
}

/// The lines of the results, one each.
spec fn results(s: Seq<GivesSaid>, rest: Seq<u8>) -> Seq<u8>
    decreases s.len(),
{
    if s.len() == 0 {
        rest
    } else {
        result(s[0], results(s.drop_first(), rest))
    }
}

/// **A text that begins with the head for `h`** and goes on with `rest`.
pub closed spec fn head(h: HeadSaid, rest: Seq<u8>) -> Seq<u8> {
    OPENS@ + (number(h.mesh as nat) + (seq![10u8] + arguments(
        h.takes,
        results(h.gives, ENDS@ + rest),
    )))
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **The first lines of `text` say what `wire` says.**
#[verifier::opaque]
pub open spec fn text_says(text: Seq<u8>, wire: ProgramWire) -> bool {
    exists|rest: Seq<u8>| text == #[trigger] head(said_by(wire), rest)
}

// One field after the other: what two texts that are equal have in front is equal, and so is what
// follows.
proof fn lemma_behind(l: Seq<u8>, x: Seq<u8>, y: Seq<u8>)
    requires
        l + x == l + y,
    ensures
        x == y,
{
    assert(x =~= (l + x).skip(l.len() as int));
    assert(y =~= (l + y).skip(l.len() as int));
}

/// Two runs of bytes that `p` holds of, each with a byte behind it that `p` does not hold of.
proof fn lemma_run(a: Seq<u8>, x: Seq<u8>, b: Seq<u8>, y: Seq<u8>, p: spec_fn(u8) -> bool)
    requires
        a + x == b + y,
        forall|i: int| 0 <= i < a.len() ==> p(#[trigger] a[i]),
        forall|i: int| 0 <= i < b.len() ==> p(#[trigger] b[i]),
        x.len() > 0 && !p(x[0]),
        y.len() > 0 && !p(y[0]),
    ensures
        a == b,
        x == y,
{
    let s = a + x;
    if a.len() < b.len() {
        assert(s[a.len() as int] == x[0]);
        assert((b + y)[a.len() as int] == b[a.len() as int]);
    }
    if b.len() < a.len() {
        assert((b + y)[b.len() as int] == y[0]);
        assert(s[b.len() as int] == a[b.len() as int]);
    }
    assert(a =~= s.take(a.len() as int));
    assert(b =~= (b + y).take(b.len() as int));
    lemma_behind(a, x, y);
}

proof fn lemma_digits(n: nat)
    ensures
        number(n).len() > 0,
        forall|i: int| 0 <= i < number(n).len() ==> is_digit(#[trigger] number(n)[i]),
    decreases n,
{
    if n >= 10 {
        lemma_digits(n / 10);
    }
}

proof fn lemma_one_number(n: nat, m: nat)
    requires
        number(n) == number(m),
    ensures
        n == m,
    decreases n,
{
    lemma_digits(n / 10);
    lemma_digits(m / 10);
    assert(number(n).last() == (48 + n % 10) as u8);
    assert(number(m).last() == (48 + m % 10) as u8);
    assert(n % 10 == m % 10);
    assert(number(n).len() == if n < 10 {
        1
    } else {
        number(n / 10).len() + 1
    });
    assert(number(m).len() == if m < 10 {
        1
    } else {
        number(m / 10).len() + 1
    });
    if n >= 10 && m >= 10 {
        assert(number(n / 10) =~= number(n).drop_last());
        assert(number(m / 10) =~= number(m).drop_last());
        lemma_one_number(n / 10, m / 10);
    }
}

proof fn lemma_number(n: nat, x: Seq<u8>, m: nat, y: Seq<u8>)
    requires
        number(n) + x == number(m) + y,
        x.len() > 0 && !is_digit(x[0]),
        y.len() > 0 && !is_digit(y[0]),
    ensures
        n == m,
        x == y,
{
    lemma_digits(n);
    lemma_digits(m);
    lemma_run(number(n), x, number(m), y, |c: u8| is_digit(c));
    lemma_one_number(n, m);
}

proof fn lemma_word(e: ElementWire, x: Seq<u8>, f: ElementWire, y: Seq<u8>)
    requires
        word(e) + x == word(f) + y,
        x.len() > 0 && x[0] == 32,
        y.len() > 0 && y[0] == 32,
    ensures
        e == f,
        x == y,
{
    lemma_run(word(e), x, word(f), y, |c: u8| c != 32);
    let (a, b) = (word(e), word(f));
    assert(a.len() == b.len() && a[0] == b[0] && a[1] == b[1] && a.last() == b.last());
}

proof fn lemma_lengths(s: Seq<u64>, first: bool, x: Seq<u8>, t: Seq<u64>, y: Seq<u8>)
    requires
        lengths(s, first, x) == lengths(t, first, y),
        x.len() > 0 && x[0] == 93,
        y.len() > 0 && y[0] == 93,
    ensures
        s == t,
        x == y,
    decreases s.len(),
{
    let (a, b) = (lengths(s, first, x), lengths(t, first, y));
    if s.len() > 0 {
        lemma_digits(s[0] as nat);
        assert(a[0] == if first {
            number(s[0] as nat)[0]
        } else {
            NEXT@[0]
        });
    }
    if t.len() > 0 {
        lemma_digits(t[0] as nat);
        assert(b[0] == if first {
            number(t[0] as nat)[0]
        } else {
            NEXT@[0]
        });
    }
    if s.len() > 0 && t.len() > 0 {
        let (more, more2) = (lengths(s.drop_first(), false, x), lengths(t.drop_first(), false, y));
        let (own, own2) = (number(s[0] as nat) + more, number(t[0] as nat) + more2);
        if !first {
            lemma_behind(NEXT@, own, own2);
        }
        lemma_no_digit(s.drop_first(), x);
        lemma_no_digit(t.drop_first(), y);
        lemma_number(s[0] as nat, more, t[0] as nat, more2);
        lemma_lengths(s.drop_first(), false, x, t.drop_first(), y);
        assert(s =~= seq![s[0]] + s.drop_first());
        assert(t =~= seq![t[0]] + t.drop_first());
    } else {
        assert(s =~= t);
    }
}

proof fn lemma_no_digit(s: Seq<u64>, x: Seq<u8>)
    requires
        x.len() > 0 && x[0] == 93,
    ensures
        lengths(s, false, x).len() > 0 && !is_digit(lengths(s, false, x)[0]),
{
    if s.len() > 0 {
        assert(lengths(s, false, x)[0] == NEXT@[0]);
    }
}

proof fn lemma_place(p: ProgramPlaceWire, x: Seq<u8>, q: ProgramPlaceWire, y: Seq<u8>)
    requires
        place(p, x) == place(q, y),
        x.len() > 0 && !is_digit(x[0]),
        y.len() > 0 && !is_digit(y[0]),
    ensures
        p == q,
        x == y,
{
    let first = |p: ProgramPlaceWire|
        match p {
            ProgramPlaceWire::OnChip(_) => ON@[0],
            ProgramPlaceWire::Whole => WHOLE@[0],
            ProgramPlaceWire::Cut { .. } => CUT@[0],
        };
    assert(place(p, x)[0] == first(p));
    assert(place(q, y)[0] == first(q));
    match (p, q) {
        (ProgramPlaceWire::OnChip(c), ProgramPlaceWire::OnChip(d)) => {
            lemma_behind(ON@, number(c as nat) + x, number(d as nat) + y);
            lemma_number(c as nat, x, d as nat, y);
        },
        (ProgramPlaceWire::Whole, ProgramPlaceWire::Whole) => {
            lemma_behind(WHOLE@, x, y);
        },
        (
            ProgramPlaceWire::Cut { axis: a, parts: n },
            ProgramPlaceWire::Cut { axis: b, parts: m },
        ) => {
            let (u, v) = (INTO@ + (number(n as nat) + x), INTO@ + (number(m as nat) + y));
            lemma_behind(CUT@, number(a as nat) + u, number(b as nat) + v);
            assert(u[0] == INTO@[0] && v[0] == INTO@[0]);
            lemma_number(a as nat, u, b as nat, v);
            lemma_behind(INTO@, number(n as nat) + x, number(m as nat) + y);
            lemma_number(n as nat, x, m as nat, y);
        },
        _ => {},
    }
}

proof fn lemma_array(a: ArraySaid, x: Seq<u8>, b: ArraySaid, y: Seq<u8>)
    requires
        array(a, x) == array(b, y),
        x.len() > 0 && !is_digit(x[0]),
        y.len() > 0 && !is_digit(y[0]),
    ensures
        a == b,
        x == y,
{
    let (p, q) = (SHAPE_ENDS@ + place(a.place, x), SHAPE_ENDS@ + place(b.place, y));
    let (u, v) = (lengths(a.shape, true, p), lengths(b.shape, true, q));
    assert((SHAPE@ + u)[0] == SHAPE@[0] && (SHAPE@ + v)[0] == SHAPE@[0]);
    lemma_word(a.element, SHAPE@ + u, b.element, SHAPE@ + v);
    lemma_behind(SHAPE@, u, v);
    assert(p[0] == SHAPE_ENDS@[0] && q[0] == SHAPE_ENDS@[0]);
    lemma_lengths(a.shape, true, p, b.shape, q);
    lemma_behind(SHAPE_ENDS@, place(a.place, x), place(b.place, y));
    lemma_place(a.place, x, b.place, y);
}

proof fn lemma_taken(d: bool, x: Seq<u8>, e: bool, y: Seq<u8>)
    requires
        taken(d, x) == taken(e, y),
    ensures
        d == e,
        x == y,
{
    assert(taken(d, x)[0] == if d {
        DONATED@[0]
    } else {
        10u8
    });
    assert(taken(e, y)[0] == if e {
        DONATED@[0]
    } else {
        10u8
    });
    if d {
        lemma_behind(DONATED@, seq![10u8] + x, seq![10u8] + y);
    }
    lemma_behind(seq![10u8], x, y);
}

/// A line of an argument has a `t` where no other line has one.
spec fn no_argument(x: Seq<u8>) -> bool {
    x.len() > 3 && x[3] != TAKES@[3]
}

proof fn lemma_argument(t: TakesSaid, x: Seq<u8>, u: TakesSaid, y: Seq<u8>)
    requires
        argument(t, x) == argument(u, y),
    ensures
        t == u,
        x == y,
{
    let (e, e2) = (taken(t.donated, x), taken(u.donated, y));
    let (a, a2) = (seq![32u8] + array(t.array, e), seq![32u8] + array(u.array, e2));
    let (n, n2) = (t.slot as nat, u.slot as nat);
    lemma_behind(TAKES@, number(n) + a, number(n2) + a2);
    assert(a[0] == 32 && a2[0] == 32);
    lemma_number(n, a, n2, a2);
    lemma_behind(seq![32u8], array(t.array, e), array(u.array, e2));
    assert(e[0] == if t.donated {
        DONATED@[0]
    } else {
        10u8
    });
    assert(e2[0] == if u.donated {
        DONATED@[0]
    } else {
        10u8
    });
    lemma_array(t.array, e, u.array, e2);
    lemma_taken(t.donated, x, u.donated, y);
}

proof fn lemma_arguments(s: Seq<TakesSaid>, x: Seq<u8>, t: Seq<TakesSaid>, y: Seq<u8>)
    requires
        arguments(s, x) == arguments(t, y),
        no_argument(x),
        no_argument(y),
    ensures
        s == t,
        x == y,
    decreases s.len(),
{
    if s.len() > 0 {
        assert(arguments(s, x)[3] == TAKES@[3]);
    }
    if t.len() > 0 {
        assert(arguments(t, y)[3] == TAKES@[3]);
    }
    if s.len() > 0 && t.len() > 0 {
        let (more, more2) = (arguments(s.drop_first(), x), arguments(t.drop_first(), y));
        lemma_argument(s[0], more, t[0], more2);
        lemma_arguments(s.drop_first(), x, t.drop_first(), y);
        lemma_first(s, t);
    } else {
        assert(s =~= t);
    }
}

/// Two lists with the same first entry and the same others are the same.
proof fn lemma_first<T>(s: Seq<T>, t: Seq<T>)
    requires
        s.len() > 0,
        t.len() > 0,
        s[0] == t[0],
        s.drop_first() == t.drop_first(),
    ensures
        s == t,
{
    assert(s =~= seq![s[0]] + s.drop_first());
    assert(t =~= seq![t[0]] + t.drop_first());
}

proof fn lemma_into(g: ProgramResultWire, x: Seq<u8>, h: ProgramResultWire, y: Seq<u8>)
    requires
        into(g, x) == into(h, y),
        x.len() > 0 && !is_digit(x[0]),
        y.len() > 0 && !is_digit(y[0]),
    ensures
        g == h,
        x == y,
{
    assert(into(g, x)[0] == if g is InPlace {
        IN_PLACE@[0]
    } else {
        SLOT@[0]
    });
    assert(into(h, y)[0] == if h is InPlace {
        IN_PLACE@[0]
    } else {
        SLOT@[0]
    });
    match (g, h) {
        (ProgramResultWire::InPlace(a), ProgramResultWire::InPlace(b)) => {
            lemma_behind(IN_PLACE@, number(a as nat) + x, number(b as nat) + y);
            lemma_number(a as nat, x, b as nat, y);
        },
        (ProgramResultWire::Fresh(a), ProgramResultWire::Fresh(b)) => {
            lemma_behind(SLOT@, number(a as nat) + x, number(b as nat) + y);
            lemma_number(a as nat, x, b as nat, y);
        },
        _ => {},
    }
}

/// A line of a result has a `g` where the last line has none.
spec fn no_result(x: Seq<u8>) -> bool {
    x.len() > 3 && x[3] != GIVES@[3]
}

proof fn lemma_result(g: GivesSaid, x: Seq<u8>, h: GivesSaid, y: Seq<u8>)
    requires
        result(g, x) == result(h, y),
    ensures
        g == h,
        x == y,
{
    let (e, e2) = (seq![10u8] + x, seq![10u8] + y);
    let (a, a2) = (seq![32u8] + array(g.array, e), seq![32u8] + array(h.array, e2));
    lemma_behind(GIVES@, into(g.into, a), into(h.into, a2));
    assert(a[0] == 32 && a2[0] == 32);
    lemma_into(g.into, a, h.into, a2);
    lemma_behind(seq![32u8], array(g.array, e), array(h.array, e2));
    assert(e[0] == 10 && e2[0] == 10);
    lemma_array(g.array, e, h.array, e2);
    lemma_behind(seq![10u8], x, y);
}

proof fn lemma_results(s: Seq<GivesSaid>, x: Seq<u8>, t: Seq<GivesSaid>, y: Seq<u8>)
    requires
        results(s, x) == results(t, y),
        no_result(x),
        no_result(y),
    ensures
        s == t,
        x == y,
    decreases s.len(),
{
    if s.len() > 0 {
        assert(results(s, x)[3] == GIVES@[3]);
    }
    if t.len() > 0 {
        assert(results(t, y)[3] == GIVES@[3]);
    }
    if s.len() > 0 && t.len() > 0 {
        let (more, more2) = (results(s.drop_first(), x), results(t.drop_first(), y));
        lemma_result(s[0], more, t[0], more2);
        lemma_results(s.drop_first(), x, t.drop_first(), y);
        lemma_first(s, t);
    } else {
        assert(s =~= t);
    }
}

/// **No two data give one head**, whatever follows it.
pub proof fn lemma_head(h: HeadSaid, x: Seq<u8>, g: HeadSaid, y: Seq<u8>)
    requires
        head(h, x) == head(g, y),
    ensures
        h == g,
        x == y,
{
    let (r, r2) = (results(h.gives, ENDS@ + x), results(g.gives, ENDS@ + y));
    let (a, a2) = (arguments(h.takes, r), arguments(g.takes, r2));
    let (n, n2) = (h.mesh as nat, g.mesh as nat);
    lemma_behind(OPENS@, number(n) + (seq![10u8] + a), number(n2) + (seq![10u8] + a2));
    lemma_number(n, seq![10u8] + a, n2, seq![10u8] + a2);
    lemma_behind(seq![10u8], a, a2);
    assert((ENDS@ + x)[3] == ENDS@[3] && (ENDS@ + y)[3] == ENDS@[3]);
    if h.gives.len() > 0 {
        assert(r[3] == GIVES@[3]);
    }
    if g.gives.len() > 0 {
        assert(r2[3] == GIVES@[3]);
    }
    lemma_arguments(h.takes, r, g.takes, r2);
    lemma_results(h.gives, ENDS@ + x, g.gives, ENDS@ + y);
    lemma_behind(ENDS@, x, y);
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **One text, one data**: two data that the first lines of one text say are the same in all but
/// the digest that each names.
pub proof fn theorem_one_text_one_data(text: Seq<u8>, a: ProgramWire, b: ProgramWire)
    requires
        text_says(text, a),
        text_says(text, b),
    ensures
        said_by(a) == said_by(b),
{
    reveal(text_says);
    let x = choose|rest: Seq<u8>| text == #[trigger] head(said_by(a), rest);
    let y = choose|rest: Seq<u8>| text == #[trigger] head(said_by(b), rest);
    lemma_head(said_by(a), x, said_by(b), y);
}

/// Two arrays have the same format, the same lengths and the same place.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn one_array(a: ProgramArrayWire, b: ProgramArrayWire) -> bool {
    a.element == b.element && a.shape@ == b.shape@ && a.place == b.place
}

/// **What it is that two data say the same**: the chips, and of each argument and each result all
/// that the data have of it.
pub proof fn lemma_said_the_same(a: ProgramWire, b: ProgramWire)
    requires
        said_by(a) == said_by(b),
    ensures
        a.mesh == b.mesh,
        a.takes@.len() == b.takes@.len(),
        a.gives@.len() == b.gives@.len(),
        forall|t: int|
            #![trigger a.takes@[t]]
            #![trigger b.takes@[t]]
            0 <= t < a.takes@.len() ==> a.takes@[t].slot == b.takes@[t].slot && a.takes@[t].donated
                == b.takes@[t].donated && one_array(a.takes@[t].array, b.takes@[t].array),
        forall|g: int|
            #![trigger a.gives@[g]]
            #![trigger b.gives@[g]]
            0 <= g < a.gives@.len() ==> a.gives@[g].into == b.gives@[g].into && one_array(
                a.gives@[g].array,
                b.gives@[g].array,
            ),
{
    let (x, y) = (said_by(a), said_by(b));
    assert(x.takes.len() == a.takes@.len() && y.takes.len() == b.takes@.len());
    assert(x.gives.len() == a.gives@.len() && y.gives.len() == b.gives@.len());
    assert forall|t: int|
        #![trigger a.takes@[t]]
        #![trigger b.takes@[t]]
        0 <= t < a.takes@.len() implies a.takes@[t].slot == b.takes@[t].slot && a.takes@[t].donated
        == b.takes@[t].donated && one_array(a.takes@[t].array, b.takes@[t].array) by {
        assert(x.takes[t] == takes_said(a.takes@[t]));
        assert(y.takes[t] == takes_said(b.takes@[t]));
    }
    assert forall|g: int|
        #![trigger a.gives@[g]]
        #![trigger b.gives@[g]]
        0 <= g < a.gives@.len() implies a.gives@[g].into == b.gives@[g].into && one_array(
        a.gives@[g].array,
        b.gives@[g].array,
    ) by {
        assert(x.gives[g] == gives_said(a.gives@[g]));
        assert(y.gives[g] == gives_said(b.gives@[g]));
    }
}

// The writers. Each adds its part to `out`, and says so of the text that follows.
/// Adds `l`.
fn append(out: &mut Vec<u8>, l: &[u8])
    ensures
        final(out)@ == old(out)@ + l@,
{
    let ghost was = out@;
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            out@ == was + l@.take(i as int),
        decreases l@.len() - i,
    {
        out.push(l[i]);
        assert(l@.take(i + 1) =~= l@.take(i as int).push(l@[i as int]));
        assert(out@ =~= was + l@.take(i + 1));
        i += 1;
    }
    assert(l@.take(i as int) =~= l@);
}

fn append_number(out: &mut Vec<u8>, n: u64)
    ensures
        final(out)@ == old(out)@ + number(n as nat),
    decreases n,
{
    let ghost was = out@;
    if n >= 10 {
        append_number(out, n / 10);
        assert(out@ == was + number(n as nat / 10));
    }
    out.push(48 + (n % 10) as u8);
    assert(out@ =~= was + number(n as nat));
}

fn append_word(out: &mut Vec<u8>, e: ElementWire)
    ensures
        final(out)@ == old(out)@ + word(e),
{
    let ghost was = out@;
    match e {
        ElementWire::Bool => append(out, &[0x69u8, 0x31u8]),  // i1
        ElementWire::I8 => append(out, &[0x69u8, 0x38u8]),  // i8
        ElementWire::I32 => append(out, &[0x69u8, 0x33u8, 0x32u8]),  // i32
        ElementWire::I64 => append(out, &[0x69u8, 0x36u8, 0x34u8]),  // i64
        ElementWire::U8 => append(out, &[0x75u8, 0x69u8, 0x38u8]),  // ui8
        ElementWire::U16 => append(out, &[0x75u8, 0x69u8, 0x31u8, 0x36u8]),  // ui16
        ElementWire::U32 => append(out, &[0x75u8, 0x69u8, 0x33u8, 0x32u8]),  // ui32
        ElementWire::F8E4M3Fn => append(
            out,
            &[0x66u8, 0x38u8, 0x45u8, 0x34u8, 0x4du8, 0x33u8, 0x46u8, 0x4eu8],
        ),  // f8E4M3FN
        ElementWire::Bf16 => append(out, &[0x62u8, 0x66u8, 0x31u8, 0x36u8]),  // bf16
        ElementWire::F16 => append(out, &[0x66u8, 0x31u8, 0x36u8]),  // f16
        ElementWire::F32 => append(out, &[0x66u8, 0x33u8, 0x32u8]),  // f32
    }
    assert(out@ =~= was + word(e));
}

proof fn lemma_joined(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>)
    ensures
        (a + b) + c == a + (b + c),
{
    assert((a + b) + c =~= a + (b + c));
}

proof fn lemma_pushed(a: Seq<u8>, b: u8, c: Seq<u8>)
    ensures
        a.push(b) + c == a + (seq![b] + c),
{
    assert(a.push(b) + c =~= a + (seq![b] + c));
}

fn append_lengths(out: &mut Vec<u8>, s: &[u64], Ghost(rest): Ghost<Seq<u8>>)
    ensures
        final(out)@ + rest == old(out)@ + lengths(s@, true, rest),
{
    let ghost was = out@;
    let mut i: usize = 0;
    assert(s@.skip(0) =~= s@);
    while i < s.len()
        invariant
            i <= s@.len(),
            out@ + lengths(s@.skip(i as int), i == 0, rest) == was + lengths(s@, true, rest),
        decreases s@.len() - i,
    {
        let ghost left = s@.skip(i as int);
        let ghost more = lengths(left.drop_first(), false, rest);
        let ghost own = number(left[0] as nat) + more;
        let ghost at = out@;
        assert(left.drop_first() =~= s@.skip(i + 1));
        if i > 0 {
            append(out, NEXT.as_slice());
            proof {
                lemma_joined(at, NEXT@, own);
            }
        }
        let ghost at2 = out@;
        assert(at2 + own == was + lengths(s@, true, rest));
        append_number(out, s[i]);
        proof {
            lemma_joined(at2, number(left[0] as nat), more);
        }
        i += 1;
    }
    assert(s@.skip(i as int).len() == 0);
}

fn append_place(out: &mut Vec<u8>, p: ProgramPlaceWire, Ghost(rest): Ghost<Seq<u8>>)
    ensures
        final(out)@ + rest == old(out)@ + place(p, rest),
{
    let ghost was = out@;
    match p {
        ProgramPlaceWire::OnChip(chip) => {
            append(out, ON.as_slice());
            append_number(out, chip as u64);
            proof {
                let n = number(chip as nat);
                lemma_joined(was + ON@, n, rest);
                lemma_joined(was, ON@, n + rest);
            }
        },
        ProgramPlaceWire::Whole => {
            append(out, WHOLE.as_slice());
            proof {
                lemma_joined(was, WHOLE@, rest);
            }
        },
        ProgramPlaceWire::Cut { axis, parts } => {
            append(out, CUT.as_slice());
            append_number(out, axis as u64);
            let ghost at = out@;
            append(out, INTO.as_slice());
            append_number(out, parts as u64);
            proof {
                let (a, n) = (number(axis as nat), number(parts as nat));
                lemma_joined(at + INTO@, n, rest);
                lemma_joined(at, INTO@, n + rest);
                lemma_joined(was + CUT@, a, INTO@ + (n + rest));
                lemma_joined(was, CUT@, a + (INTO@ + (n + rest)));
            }
        },
    }
}

fn append_array(out: &mut Vec<u8>, a: &ProgramArrayWire, Ghost(rest): Ghost<Seq<u8>>)
    ensures
        final(out)@ + rest == old(out)@ + array(array_said(*a), rest),
{
    let ghost was = out@;
    let ghost behind = SHAPE_ENDS@ + place(a.place, rest);
    let ghost shape = lengths(a.shape@, true, behind);
    append_word(out, a.element);
    append(out, SHAPE.as_slice());
    let ghost at = out@;
    append_lengths(out, a.shape.as_slice(), Ghost(behind));
    let ghost at2 = out@;
    append(out, SHAPE_ENDS.as_slice());
    proof {
        lemma_joined(at2, SHAPE_ENDS@, place(a.place, rest));
    }
    append_place(out, a.place, Ghost(rest));
    proof {
        lemma_joined(was + word(a.element), SHAPE@, shape);
        lemma_joined(was, word(a.element), SHAPE@ + shape);
    }
}

/// Adds the line of `t`.
fn append_argument(out: &mut Vec<u8>, t: &ProgramTakesWire, Ghost(rest): Ghost<Seq<u8>>)
    ensures
        final(out)@ + rest == old(out)@ + argument(takes_said(*t), rest),
{
    let ghost was = out@;
    let ghost end = taken(t.donated, rest);
    let ghost value = array(array_said(t.array), end);
    append(out, TAKES.as_slice());
    append_number(out, t.slot as u64);
    let ghost at = out@;
    out.push(32);
    proof {
        let n = number(t.slot as nat);
        lemma_pushed(at, 32, value);
        lemma_joined(was + TAKES@, n, seq![32u8] + value);
        lemma_joined(was, TAKES@, n + (seq![32u8] + value));
    }
    append_array(out, &t.array, Ghost(end));
    let ghost at2 = out@;
    if t.donated {
        append(out, DONATED.as_slice());
        proof {
            lemma_joined(at2, DONATED@, seq![10u8] + rest);
        }
    }
    let ghost at3 = out@;
    out.push(10);
    proof {
        lemma_pushed(at3, 10, rest);
    }
}

/// Adds the line of `g`.
fn append_result(out: &mut Vec<u8>, g: &ProgramGivesWire, Ghost(rest): Ghost<Seq<u8>>)
    ensures
        final(out)@ + rest == old(out)@ + result(gives_said(*g), rest),
{
    let ghost was = out@;
    let ghost value = array(array_said(g.array), seq![10u8] + rest);
    append(out, GIVES.as_slice());
    append_into(out, g.into, Ghost(seq![32u8] + value));
    let ghost at = out@;
    out.push(32);
    proof {
        lemma_pushed(at, 32, value);
        lemma_joined(was, GIVES@, into(g.into, seq![32u8] + value));
    }
    append_array(out, &g.array, Ghost(seq![10u8] + rest));
    let ghost at2 = out@;
    out.push(10);
    proof {
        lemma_pushed(at2, 10, rest);
    }
}

fn append_into(out: &mut Vec<u8>, g: ProgramResultWire, Ghost(rest): Ghost<Seq<u8>>)
    ensures
        final(out)@ + rest == old(out)@ + into(g, rest),
{
    let ghost was = out@;
    match g {
        ProgramResultWire::InPlace(argument) => {
            append(out, IN_PLACE.as_slice());
            append_number(out, argument as u64);
            proof {
                let n = number(argument as nat);
                lemma_joined(was + IN_PLACE@, n, rest);
                lemma_joined(was, IN_PLACE@, n + rest);
            }
        },
        ProgramResultWire::Fresh(slot) => {
            append(out, SLOT.as_slice());
            append_number(out, slot as u64);
            proof {
                let n = number(slot as nat);
                lemma_joined(was + SLOT@, n, rest);
                lemma_joined(was, SLOT@, n + rest);
            }
        },
    }
}

fn append_arguments(out: &mut Vec<u8>, s: &[ProgramTakesWire], Ghost(rest): Ghost<Seq<u8>>)
    ensures
        final(out)@ + rest == old(out)@ + arguments(
            Seq::new(s@.len(), |i: int| takes_said(s@[i])),
            rest,
        ),
{
    let ghost was = out@;
    let ghost all = Seq::new(s@.len(), |i: int| takes_said(s@[i]));
    let mut i: usize = 0;
    assert(all.skip(0) =~= all);
    while i < s.len()
        invariant
            i <= s@.len(),
            all == Seq::new(s@.len(), |i: int| takes_said(s@[i])),
            out@ + arguments(all.skip(i as int), rest) == was + arguments(all, rest),
        decreases s@.len() - i,
    {
        let ghost left = all.skip(i as int);
        let ghost more = arguments(left.drop_first(), rest);
        assert(left.drop_first() =~= all.skip(i + 1));
        assert(left[0] == takes_said(s@[i as int]));
        append_argument(out, &s[i], Ghost(more));
        i += 1;
    }
    assert(all.skip(i as int).len() == 0);
}

fn append_results(out: &mut Vec<u8>, s: &[ProgramGivesWire], Ghost(rest): Ghost<Seq<u8>>)
    ensures
        final(out)@ + rest == old(out)@ + results(
            Seq::new(s@.len(), |i: int| gives_said(s@[i])),
            rest,
        ),
{
    let ghost was = out@;
    let ghost all = Seq::new(s@.len(), |i: int| gives_said(s@[i]));
    let mut i: usize = 0;
    assert(all.skip(0) =~= all);
    while i < s.len()
        invariant
            i <= s@.len(),
            all == Seq::new(s@.len(), |i: int| gives_said(s@[i])),
            out@ + results(all.skip(i as int), rest) == was + results(all, rest),
        decreases s@.len() - i,
    {
        let ghost left = all.skip(i as int);
        let ghost more = results(left.drop_first(), rest);
        assert(left.drop_first() =~= all.skip(i + 1));
        assert(left[0] == gives_said(s@[i as int]));
        append_result(out, &s[i], Ghost(more));
        i += 1;
    }
    assert(all.skip(i as int).len() == 0);
}

/// `wire` says these chips, arguments and results.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn made_of(
    wire: ProgramWire,
    mesh: u32,
    takes: Seq<ProgramTakesWire>,
    gives: Seq<ProgramGivesWire>,
) -> bool {
    wire.mesh == mesh && wire.takes@ == takes && wire.gives@ == gives
}

/// The head for a program on `mesh` chips that takes `takes` and gives `gives`.
fn written(mesh: u32, takes: &[ProgramTakesWire], gives: &[ProgramGivesWire]) -> (r: Vec<u8>)
    ensures
        forall|wire: ProgramWire, rest: Seq<u8>|
            made_of(wire, mesh, takes@, gives@) ==> #[trigger] head(said_by(wire), rest) == r@
                + rest,
{
    let mut out: Vec<u8> = Vec::new();
    let ghost h = HeadSaid {
        mesh,
        takes: Seq::new(takes@.len(), |i: int| takes_said(takes@[i])),
        gives: Seq::new(gives@.len(), |i: int| gives_said(gives@[i])),
    };
    let ghost none = Seq::<u8>::empty();
    let ghost lines = results(h.gives, ENDS@ + none);
    append(&mut out, OPENS.as_slice());
    append_number(&mut out, mesh as u64);
    out.push(10);
    let ghost at = out@;
    append_arguments(&mut out, takes, Ghost(lines));
    append_results(&mut out, gives, Ghost(ENDS@ + none));
    let ghost at2 = out@;
    append(&mut out, ENDS.as_slice());
    proof {
        let n = number(mesh as nat);
        let all = arguments(h.takes, lines);
        assert(ENDS@ + none =~= ENDS@);
        assert(OPENS@ + n =~= Seq::<u8>::empty() + OPENS@ + n);
        lemma_pushed(OPENS@ + n, 10, all);
        lemma_joined(OPENS@, n, seq![10u8] + all);
        assert forall|wire: ProgramWire, rest: Seq<u8>|
            made_of(wire, mesh, takes@, gives@) implies #[trigger] head(said_by(wire), rest) == out@
            + rest by {
            assert(said_by(wire).takes =~= h.takes);
            assert(said_by(wire).gives =~= h.gives);
            lemma_goes_on(h, rest);
        }
    }
    out
}

/// What follows a head stands behind it and nowhere else.
proof fn lemma_goes_on(h: HeadSaid, rest: Seq<u8>)
    ensures
        head(h, rest) == head(h, Seq::empty()) + rest,
{
    let none = Seq::<u8>::empty();
    let (end, end2) = (ENDS@ + none, ENDS@ + rest);
    assert(end2 =~= end + rest);
    lemma_results_go_on(h.gives, end, rest);
    let gives = results(h.gives, end);
    lemma_arguments_go_on(h.takes, gives, rest);
    let (n, takes) = (number(h.mesh as nat), arguments(h.takes, gives));
    lemma_joined(seq![10u8], takes, rest);
    lemma_joined(n, seq![10u8] + takes, rest);
    lemma_joined(OPENS@, n + (seq![10u8] + takes), rest);
}

proof fn lemma_lengths_go_on(s: Seq<u64>, first: bool, x: Seq<u8>, y: Seq<u8>)
    ensures
        lengths(s, first, x + y) == lengths(s, first, x) + y,
    decreases s.len(),
{
    if s.len() > 0 {
        let (n, more) = (number(s[0] as nat), lengths(s.drop_first(), false, x));
        lemma_lengths_go_on(s.drop_first(), false, x, y);
        lemma_joined(n, more, y);
        lemma_joined(NEXT@, n + more, y);
    }
}

proof fn lemma_place_goes_on(p: ProgramPlaceWire, x: Seq<u8>, y: Seq<u8>)
    ensures
        place(p, x + y) == place(p, x) + y,
{
    match p {
        ProgramPlaceWire::OnChip(chip) => {
            lemma_joined(number(chip as nat), x, y);
            lemma_joined(ON@, number(chip as nat) + x, y);
        },
        ProgramPlaceWire::Whole => {
            lemma_joined(WHOLE@, x, y);
        },
        ProgramPlaceWire::Cut { axis, parts } => {
            let (a, n) = (number(axis as nat), number(parts as nat));
            lemma_joined(n, x, y);
            lemma_joined(INTO@, n + x, y);
            lemma_joined(a, INTO@ + (n + x), y);
            lemma_joined(CUT@, a + (INTO@ + (n + x)), y);
        },
    }
}

proof fn lemma_array_goes_on(a: ArraySaid, x: Seq<u8>, y: Seq<u8>)
    ensures
        array(a, x + y) == array(a, x) + y,
{
    let p = SHAPE_ENDS@ + place(a.place, x);
    let shape = lengths(a.shape, true, p);
    lemma_place_goes_on(a.place, x, y);
    lemma_joined(SHAPE_ENDS@, place(a.place, x), y);
    lemma_lengths_go_on(a.shape, true, p, y);
    lemma_joined(SHAPE@, shape, y);
    lemma_joined(word(a.element), SHAPE@ + shape, y);
}

proof fn lemma_argument_goes_on(t: TakesSaid, x: Seq<u8>, y: Seq<u8>)
    ensures
        argument(t, x + y) == argument(t, x) + y,
{
    let end = taken(t.donated, x);
    let value = array(t.array, end);
    let n = number(t.slot as nat);
    lemma_joined(seq![10u8], x, y);
    lemma_joined(DONATED@, seq![10u8] + x, y);
    lemma_array_goes_on(t.array, end, y);
    lemma_joined(seq![32u8], value, y);
    lemma_joined(n, seq![32u8] + value, y);
    lemma_joined(TAKES@, n + (seq![32u8] + value), y);
}

proof fn lemma_arguments_go_on(s: Seq<TakesSaid>, x: Seq<u8>, y: Seq<u8>)
    ensures
        arguments(s, x + y) == arguments(s, x) + y,
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_arguments_go_on(s.drop_first(), x, y);
        lemma_argument_goes_on(s[0], arguments(s.drop_first(), x), y);
    }
}

proof fn lemma_result_goes_on(g: GivesSaid, x: Seq<u8>, y: Seq<u8>)
    ensures
        result(g, x + y) == result(g, x) + y,
{
    let value = array(g.array, seq![10u8] + x);
    let line = seq![32u8] + value;
    lemma_joined(seq![10u8], x, y);
    lemma_array_goes_on(g.array, seq![10u8] + x, y);
    lemma_joined(seq![32u8], value, y);
    let n = match g.into {
        ProgramResultWire::InPlace(argument) => number(argument as nat),
        ProgramResultWire::Fresh(slot) => number(slot as nat),
    };
    lemma_joined(n, line, y);
    lemma_joined(IN_PLACE@, n + line, y);
    lemma_joined(SLOT@, n + line, y);
    lemma_joined(GIVES@, into(g.into, line), y);
}

proof fn lemma_results_go_on(s: Seq<GivesSaid>, x: Seq<u8>, y: Seq<u8>)
    ensures
        results(s, x + y) == results(s, x) + y,
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_results_go_on(s.drop_first(), x, y);
        lemma_result_goes_on(s[0], results(s.drop_first(), x), y);
    }
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **The text whose first lines say this program**, on `mesh` chips, and which goes on with `rest`.
#[must_use]
pub fn with_head(
    mesh: u32,
    takes: &[ProgramTakesWire],
    gives: &[ProgramGivesWire],
    rest: &[u8],
) -> (r: Vec<u8>)
    ensures
        forall|wire: ProgramWire|
            made_of(wire, mesh, takes@, gives@) ==> #[trigger] text_says(r@, wire) && r@ == head(
                said_by(wire),
                rest@,
            ),
{
    let mut out = written(mesh, takes, gives);
    let ghost own = out@;
    append(&mut out, rest);
    proof {
        reveal(text_says);
        assert forall|wire: ProgramWire|
            made_of(wire, mesh, takes@, gives@) implies #[trigger] text_says(out@, wire) && out@
            == head(said_by(wire), rest@) by {
            assert(out@ == head(said_by(wire), rest@));
        }
    }
    out
}

/// **Whether the first lines of `text` say what `wire` says.**
pub fn check_head(text: &[u8], wire: &ProgramWire) -> (r: bool)
    ensures
        r ==> text_says(text@, *wire),
{
    let own = written(wire.mesh, wire.takes.as_slice(), wire.gives.as_slice());
    if own.len() > text.len() {
        return false;
    }
    let same = same_bytes(slice_subrange(text, 0, own.len()), own.as_slice());
    proof {
        if same {
            reveal(text_says);
            let rest = text@.skip(own@.len() as int);
            assert(text@ =~= own@ + rest);
            assert(text@ == head(said_by(*wire), rest));
        }
    }
    same
}

} // verus!
