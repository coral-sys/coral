//! **The running printer** ([`print`](print())): a list of lines to the bytes that `bytes_of`
//! gives. First it checks the whole list (`is_well_made`). After that every piece can be written.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::ptr_arg,
    reason = "a list is made of Vecs, and the definitions speak of their views"
)]
use crate::lines::*;
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use crate::number::{is_float, ten_to};
#[cfg(verus_keep_ghost)]
use crate::value::operands;
use super::*;
#[cfg(verus_keep_ghost)]
use vstd::string::StringSliceAdditionalSpecFns;

mod asked;
use asked::is_well_made;

verus! {

// ---------------------------------------------------------------- Forms
fn bytes(w: &str) -> (r: Vec<u8>)
    ensures
        r@ == b(w),
{
    let mut all: Vec<u8> = Vec::new();
    all.extend_from_slice(w.as_bytes());
    proof {
        reveal(b);
        assert(all@ =~= b(w));
    }
    all
}

fn add(all: &mut Vec<u8>, more: &[u8])
    ensures
        final(all)@ == old(all)@ + more@,
{
    all.extend_from_slice(more);
    assert(all@ =~= old(all)@ + more@);
}

/// The bytes of one piece of a text.
struct Written {
    bytes: Vec<u8>,
}

/// What goes into a form, or between commas.
struct Holes {
    all: Vec<Written>,
}

impl Holes {
    spec fn view(&self) -> Seq<TextPart> {
        Seq::new(self.all@.len(), |i: int| piece(self.all@[i].bytes@))
    }

    fn none() -> (r: Self)
        ensures
            r@ == Seq::<TextPart>::empty(),
    {
        let r = Holes { all: Vec::new() };
        assert(r@ =~= Seq::<TextPart>::empty());
        r
    }

    fn with(self, x: Vec<u8>) -> (r: Self)
        ensures
            r@ == self@.push(piece(x@)),
    {
        let mut all = self.all;
        all.push(Written { bytes: x });
        let r = Holes { all };
        assert(r@ =~= self@.push(piece(x@)));
        r
    }

    fn word(self, w: &str) -> (r: Self)
        ensures
            r@ == self@.push(piece(b(w))),
    {
        self.with(bytes(w))
    }
}

/// The form with its holes filled.
fn fill(word: &str, holes: Holes) -> (r: Vec<u8>)
    ensures
        r@ == form(word, holes@),
{
    let w = word.as_bytes();
    let (mut all, mut i, mut h): (Vec<u8>, usize, usize) = (Vec::new(), 0, 0);
    proof {
        reveal(b);
        assert(w@.skip(0) =~= w@ && holes@.skip(0) =~= holes@);
        assert(all@ + filled(w@, holes@) =~= filled(w@, holes@));
    }
    while i < w.len()
        invariant
            i <= w@.len(),
            h <= holes@.len(),
            w@ == b(word),
            all@ + filled(w@.skip(i as int), holes@.skip(h as int)) == filled(w@, holes@),
        decreases w@.len() - i,
    {
        let ghost (was, rest, left) = (all@, w@.skip(i as int), holes@.skip(h as int));
        assert(rest[0] == w@[i as int] && rest.skip(1) =~= w@.skip(i + 1));
        if w[i] != 36 {
            all.push(w[i]);
            assert(all@ + filled(rest.skip(1), left) =~= was + filled(rest, left));
        } else if h < holes.all.len() {
            assert(left[0] == holes@[h as int] && left.skip(1) =~= holes@.skip(h + 1));
            add(&mut all, holes.all[h].bytes.as_slice());
            assert(all@ + filled(rest.skip(1), left.skip(1)) =~= was + filled(rest, left));
            h += 1;
        }
        i += 1;
    }
    assert(all@ + filled(w@.skip(i as int), holes@.skip(h as int)) =~= all@);
    all
}

/// One item more of a list.
proof fn lemma_next<T>(all: Seq<T>, i: int)
    requires
        0 <= i < all.len(),
    ensures
        all.take(i + 1).drop_last() == all.take(i),
        all.take(i + 1).last() == all[i],
        all.take(i + 1).len() == i + 1,
{
    assert(all.take(i + 1).drop_last() =~= all.take(i));
}

/// The parts with a comma between them.
fn joined(parts: Holes) -> (r: Vec<u8>)
    ensures
        r@ == commas(parts@),
{
    let (mut all, mut i): (Vec<u8>, usize) = (Vec::new(), 0);
    while i < parts.all.len()
        invariant
            i <= parts@.len(),
            all@ == commas(parts@.take(i as int)),
        decreases parts@.len() - i,
    {
        proof {
            lemma_next(parts@, i as int);
        }
        if i > 0 {
            add(&mut all, bytes(", ").as_slice());
        }
        add(&mut all, parts.all[i].bytes.as_slice());
        assert(Seq::<u8>::empty() + parts@[i as int].bytes =~= parts@[i as int].bytes);
        i += 1;
    }
    assert(parts@.take(i as int) =~= parts@);
    all
}

fn number_of(n: u64) -> (r: Vec<u8>)
    ensures
        r@ == number(n as nat),
    decreases n,
{
    let mut all = if n < 10 {
        Vec::new()
    } else {
        number_of(n / 10)
    };
    assert(n < 10 ==> all@ =~= seq![]);
    all.push((48 + n % 10) as u8);
    all
}

fn digits_of(n: u64, places: u32) -> (r: Vec<u8>)
    ensures
        r@ == digits(n as nat, places as nat),
    decreases places,
{
    if places == 0 {
        let none: Vec<u8> = Vec::new();
        assert(none@ =~= seq![]);
        return none;
    }
    let mut all = digits_of(n / 10, places - 1);
    all.push((48 + n % 10) as u8);
    all
}

fn numbers_of(all: &Vec<u64>) -> (r: Vec<u8>)
    ensures
        r@ == numbers(all@),
{
    let (mut parts, mut i) = (Holes::none(), 0usize);
    while i < all.len()
        invariant
            i <= all@.len(),
            parts@ == each_number(all@).take(i as int),
        decreases all@.len() - i,
    {
        parts = parts.with(number_of(all[i]));
        i += 1;
        assert(parts@ =~= each_number(all@).take(i as int));
    }
    assert(parts@ =~= each_number(all@));
    joined(parts)
}

fn array_of(all: &Vec<u64>) -> (r: Vec<u8>)
    ensures
        r@ == array(all@),
{
    if all.len() == 0 {
        bytes("array<i64>")
    } else {
        fill("array<i64: $>", Holes::none().with(numbers_of(all)))
    }
}

fn run_of(from: u64, n: u64) -> (r: Vec<u64>)
    requires
        from + n <= u64::MAX,
    ensures
        r@ == run(from as nat, n as nat),
{
    let (mut all, mut i): (Vec<u64>, u64) = (Vec::new(), 0);
    while i < n
        invariant
            i <= n,
            from + n <= u64::MAX,
            all@ == run(from as nat, i as nat),
        decreases n - i,
    {
        all.push(from + i);
        i += 1;
        assert(all@ =~= run(from as nat, i as nat));
    }
    assert(all@ =~= run(from as nat, n as nat));
    all
}

fn ones_of(n: u64) -> (r: Vec<u64>)
    ensures
        r@ == ones(n as nat),
{
    let (mut all, mut i): (Vec<u64>, u64) = (Vec::new(), 0);
    while i < n
        invariant
            i <= n,
            all@ == ones(i as nat),
        decreases n - i,
    {
        all.push(1);
        i += 1;
        assert(all@ =~= ones(i as nat));
    }
    assert(all@ =~= ones(n as nat));
    all
}

fn ends_of(starts: &Vec<u64>, shape: &Vec<u64>) -> (r: Vec<u64>)
    requires
        starts_fit(starts@, shape@),
    ensures
        r@ == ends(starts@, shape@),
{
    let (mut all, mut d): (Vec<u64>, usize) = (Vec::new(), 0);
    while d < starts.len()
        invariant
            d <= starts@.len(),
            starts_fit(starts@, shape@),
            all@ == ends(starts@, shape@).take(d as int),
        decreases starts@.len() - d,
    {
        all.push(starts[d] + shape[d]);
        d += 1;
        assert(all@ =~= ends(starts@, shape@).take(d as int));
    }
    assert(all@ =~= ends(starts@, shape@));
    all
}

/// The sizes of what is taken: 1 in the first `k` dimensions, and the others whole.
fn sizes_of(shape: &Vec<u64>, k: u64) -> (r: Vec<u64>)
    requires
        k <= shape@.len(),
    ensures
        r@ == ones(k as nat) + shape@.skip(k as int),
{
    assert(k <= shape.len());
    let mut all = ones_of(k);
    let mut d: usize = k as usize;
    assert(all@ =~= ones(k as nat) + shape@.skip(k as int).take(0));
    while d < shape.len()
        invariant
            k <= d <= shape@.len(),
            all@ == ones(k as nat) + shape@.skip(k as int).take(d - k),
        decreases shape@.len() - d,
    {
        all.push(shape[d]);
        d += 1;
        assert(all@ =~= ones(k as nat) + shape@.skip(k as int).take(d - k));
    }
    assert(all@ =~= ones(k as nat) + shape@.skip(k as int));
    all
}

// ---------------------------------------------------------------- Types and names
fn element_word(e: Element) -> (r: &'static str)
    ensures
        b(r) == element(e),
{
    match e {
        Element::Bool => "i1",
        Element::I8 => "i8",
        Element::I32 => "i32",
        Element::I64 => "i64",
        Element::U8 => "ui8",
        Element::U16 => "ui16",
        Element::U32 => "ui32",
        Element::F8E4M3Fn => "f8E4M3FN",
        Element::Bf16 => "bf16",
        Element::F16 => "f16",
        Element::F32 => "f32",
    }
}

fn kind_of(e: Element, shape: &Vec<u64>) -> (r: Vec<u8>)
    ensures
        r@ == kind(e, shape@),
{
    let (mut all, mut d): (Vec<u8>, usize) = (Vec::new(), 0);
    assert(all@ =~= lengths(shape@.take(0)));
    while d < shape.len()
        invariant
            d <= shape@.len(),
            all@ == lengths(shape@.take(d as int)),
        decreases shape@.len() - d,
    {
        proof {
            lemma_next(shape@, d as int);
        }
        add(&mut all, number_of(shape[d]).as_slice());
        add(&mut all, bytes("x").as_slice());
        d += 1;
    }
    assert(shape@.take(d as int) =~= shape@);
    fill("tensor<$$>", Holes::none().with(all).word(element_word(e)))
}

/// The type of one number.
fn one_of(e: Element) -> (r: Vec<u8>)
    ensures
        r@ == kind(e, seq![]),
{
    let none: Vec<u64> = Vec::new();
    assert(none@ =~= seq![]);
    kind_of(e, &none)
}

fn kinds_of(t: &ProgramText, all: &Vec<usize>) -> (r: Vec<u8>)
    requires
        all_below(all@, t.values@.len() as int),
    ensures
        r@ == kinds(*t, all@),
{
    let (mut parts, mut i) = (Holes::none(), 0usize);
    while i < all.len()
        invariant
            i <= all@.len(),
            all_below(all@, t.values@.len() as int),
            parts@ == each_kind(*t, all@).take(i as int),
        decreases all@.len() - i,
    {
        let x = &t.values[all[i]];
        parts = parts.with(kind_of(x.element, &x.shape));
        i += 1;
        assert(parts@ =~= each_kind(*t, all@).take(i as int));
    }
    assert(parts@ =~= each_kind(*t, all@));
    joined(parts)
}

fn results_of(line: &Line) -> (r: usize)
    ensures
        r == results(*line),
{
    match line {
        Line::Sort { xs } => xs.len(),
        Line::Call { results, .. } => *results,
        _ => 1,
    }
}

/// Of each of the first values how many lines stand before it.
spec fn numbered(t: ProgramText, at: Seq<u64>) -> bool {
    at.len() <= t.values@.len() && forall|v: int|
        0 <= v < at.len() ==> #[trigger] at[v] == lines_before(t, v)
}

fn name_of(t: &ProgramText, at: &Vec<u64>, v: usize) -> (r: Vec<u8>)
    requires
        numbered(*t, at@),
        v < at@.len(),
        value_fits(*t, v as int),
    ensures
        r@ == name(*t, v as int),
{
    let own = Holes::none();
    match &t.values[v].line {
        Line::Argument(n) => fill("%arg$", own.with(number_of(*n as u64))),
        Line::Part { of, which } => fill(
            "%v$#$",
            own.with(number_of(at[*of])).with(number_of(*which as u64)),
        ),
        line => if results_of(line) == 1 {
            fill("%v$", own.with(number_of(at[v])))
        } else {
            fill("%v$#0", own.with(number_of(at[v])))
        },
    }
}

fn names_of(t: &ProgramText, at: &Vec<u64>, all: &Vec<usize>) -> (r: Vec<u8>)
    requires
        well_made(*t),
        numbered(*t, at@),
        all_below(all@, at@.len() as int),
    ensures
        r@ == names(*t, all@),
{
    let (mut parts, mut i) = (Holes::none(), 0usize);
    while i < all.len()
        invariant
            i <= all@.len(),
            well_made(*t),
            numbered(*t, at@),
            all_below(all@, at@.len() as int),
            parts@ == each_name(*t, all@).take(i as int),
        decreases all@.len() - i,
    {
        assert(value_fits(*t, all@[i as int] as int));
        parts = parts.with(name_of(t, at, all[i]));
        i += 1;
        assert(parts@ =~= each_name(*t, all@).take(i as int));
    }
    assert(parts@ =~= each_name(*t, all@));
    joined(parts)
}

// ---------------------------------------------------------------- Constants
fn sign_word(minus: bool) -> (r: &'static str)
    ensures
        b(r) == sign(minus),
{
    if minus {
        "-"
    } else {
        ""
    }
}

fn truth_word(yes: bool) -> (r: &'static str)
    ensures
        b(r) == truth(yes),
{
    if yes {
        "true"
    } else {
        "false"
    }
}

fn has_floats(e: Element) -> (r: bool)
    ensures
        r == is_float(e),
{
    proof {
        reveal(is_float);
    }
    matches!(e, Element::Bf16 | Element::F16 | Element::F32 | Element::F8E4M3Fn)
}

/// `a` is the word of `w`, where there is one.
spec fn word_is(a: Option<&'static str>, w: Option<Seq<u8>>) -> bool {
    match a {
        Some(a) => w == Some(b(a)),
        None => w is None,
    }
}

fn infinity_word(e: Element, minus: bool) -> (r: Option<&'static str>)
    ensures
        word_is(r, infinity(e, minus)),
{
    match (e, minus) {
        (Element::Bf16, true) => Some("0xFF80"),
        (Element::Bf16, false) => Some("0x7F80"),
        (Element::F16, true) => Some("0xFC00"),
        (Element::F16, false) => Some("0x7C00"),
        (Element::F32, true) => Some("0xFF800000"),
        (Element::F32, false) => Some("0x7F800000"),
        _ => None,
    }
}

fn constant_of(n: Number, e: Element) -> (r: Vec<u8>)
    requires
        constant_fits(n, e),
    ensures
        r@ == constant(n, e),
{
    let own = Holes::none();
    match n {
        Number::Truth(yes) => bytes(truth_word(yes)),
        Number::Whole { minus, size } => fill(
            "$$",
            own.word(sign_word(minus)).with(number_of(size)),
        ),
        Number::Decimal { minus, whole, part, places, low, power } => fill(
            "$$.$e$$",
            own.word(sign_word(minus)).with(number_of(whole)).with(digits_of(part, places)).word(
                sign_word(low),
            ).with(number_of(power)),
        ),
        Number::Infinity { minus } => match infinity_word(e, minus) {
            Some(w) => bytes(w),
            None => bytes(""),
        },
        Number::TwiceRootOfTwoOverPi => bytes("1.595769121605731e0"),
    }
}

/// `n` has at most so many digits.
fn has_digits(n: u64, places: u32) -> (r: bool)
    ensures
        r ==> n as real + 1real <= ten_to(places as nat),
    decreases places,
{
    proof {
        reveal_with_fuel(ten_to, 2);
    }
    if places == 0 {
        return n == 0;
    }
    if !has_digits(n / 10, places - 1) {
        return false;
    }
    proof {
        let (q, all) = ((n / 10) as int, ten_to((places - 1) as nat));
        assert(n as int + 1 <= 10 * q + 10);
        assert(n as real + 1real <= 10real * (q as real) + 10real);
        assert(ten_to(places as nat) == 10real * all);
    }
    true
}

/// Whether it is the decimal that would be written as `TwiceRootOfTwoOverPi` is.
fn is_written_as_named(n: Number) -> (r: bool)
    ensures
        r == has_named_digits(n),
{
    match n {
        Number::Decimal { minus, whole, part, places, low, power } => !minus && whole == 1 && part
            == 595_769_121_605_731 && places == 15 && !low && power == 0,
        _ => false,
    }
}

fn is_constant_of(n: Number, e: Element) -> (r: bool)
    ensures
        r ==> constant_fits(n, e),
{
    match n {
        Number::Truth(_) => matches!(e, Element::Bool),
        Number::Whole { .. } => !has_floats(e) && !matches!(e, Element::Bool),
        // More digits than these hold no number of 64 bits.
        Number::Decimal { part, places, .. } => has_floats(e) && 0 < places && places <= 64
            && has_digits(part, places) && !is_written_as_named(n),
        Number::Infinity { minus } => infinity_word(e, minus).is_some(),
        Number::TwiceRootOfTwoOverPi => has_floats(e),
    }
}

// ---------------------------------------------------------------- Words of an operation
fn order_word(by: Comparison) -> (r: &'static str)
    ensures
        b(r) == order(by),
{
    match by {
        Comparison::Eq => "EQ",
        Comparison::Ne => "NE",
        Comparison::Lt => "LT",
        Comparison::Le => "LE",
        Comparison::Gt => "GT",
        Comparison::Ge => "GE",
    }
}

fn fold_word(by: Reduction) -> (r: &'static str)
    ensures
        b(r) == fold(by),
{
    match by {
        Reduction::Add => "add",
        Reduction::Maximum => "maximum",
        Reduction::Minimum => "minimum",
    }
}

fn start_of(by: Reduction, e: Element) -> (r: Option<Number>)
    ensures
        r == start(by, e),
{
    let (minus, size) = match (by, e) {
        (Reduction::Add, Element::I32)
        | (Reduction::Add, Element::I64)
        | (Reduction::Add, Element::U32)
        | (Reduction::Maximum, Element::U32) => (false, 0),
        (Reduction::Add, _) => {
            let zero = Number::Decimal {
                minus: false,
                whole: 0,
                part: 0,
                places: 1,
                low: false,
                power: 0,
            };
            return if has_floats(e) {
                Some(zero)
            } else {
                None
            };
        },
        (Reduction::Maximum, Element::Bool) => return Some(Number::Truth(false)),
        (Reduction::Minimum, Element::Bool) => return Some(Number::Truth(true)),
        (Reduction::Maximum, Element::I32) => (true, 0x8000_0000),
        (Reduction::Minimum, Element::I32) => (false, 0x7FFF_FFFF),
        (Reduction::Maximum, Element::I64) => (true, 0x8000_0000_0000_0000),
        (Reduction::Minimum, Element::I64) => (false, 0x7FFF_FFFF_FFFF_FFFF),
        (Reduction::Minimum, Element::U32) => (false, 0xFFFF_FFFF),
        (_, _) => {
            let minus = matches!(by, Reduction::Maximum);
            return if infinity_word(e, minus).is_some() {
                Some(Number::Infinity { minus })
            } else {
                None
            };
        },
    };
    Some(Number::Whole { minus, size })
}

fn operation_word(line: &Line) -> (r: &'static str)
    ensures
        b(r) == operation(*line),
{
    match line {
        Line::Argument(_) | Line::Part { .. } => "",
        Line::Constant(_) => "stablehlo.constant",
        Line::Iota { .. } => "stablehlo.iota",
        Line::ChipIndex => "stablehlo.replica_id",
        Line::Convert(_) => "stablehlo.convert",
        Line::BitcastConvert(_) => "stablehlo.bitcast_convert",
        Line::IsFinite(_) => "stablehlo.is_finite",
        Line::Unary(UnaryOp::Negate, _) => "stablehlo.negate",
        Line::Unary(UnaryOp::Exponential, _) => "stablehlo.exponential",
        Line::Unary(UnaryOp::Log, _) => "stablehlo.log",
        Line::Unary(UnaryOp::LogPlusOne, _) => "stablehlo.log_plus_one",
        Line::Unary(UnaryOp::Sqrt, _) => "stablehlo.sqrt",
        Line::Unary(UnaryOp::Rsqrt, _) => "stablehlo.rsqrt",
        Line::Unary(UnaryOp::Cosine, _) => "stablehlo.cosine",
        Line::Unary(UnaryOp::Sine, _) => "stablehlo.sine",
        Line::Unary(UnaryOp::Not, _) => "stablehlo.not",
        Line::Binary(BinaryOp::Add, _, _) => "stablehlo.add",
        Line::Binary(BinaryOp::Subtract, _, _) => "stablehlo.subtract",
        Line::Binary(BinaryOp::Multiply, _, _) => "stablehlo.multiply",
        Line::Binary(BinaryOp::Divide, _, _) => "stablehlo.divide",
        Line::Binary(BinaryOp::Maximum, _, _) => "stablehlo.maximum",
        Line::Binary(BinaryOp::Minimum, _, _) => "stablehlo.minimum",
        Line::Binary(BinaryOp::And, _, _) => "stablehlo.and",
        Line::Binary(BinaryOp::Or, _, _) => "stablehlo.or",
        Line::Binary(BinaryOp::Xor, _, _) => "stablehlo.xor",
        Line::Binary(BinaryOp::ShiftRightLogical, _, _) => "stablehlo.shift_right_logical",
        Line::Compare(_, _, _) => "stablehlo.compare",
        Line::Select(_, _, _) => "stablehlo.select",
        Line::Reshape(_) => "stablehlo.reshape",
        Line::Barrier(_) => "stablehlo.optimization_barrier",
        Line::Transpose { .. } => "stablehlo.transpose",
        Line::Broadcast { .. } => "stablehlo.broadcast_in_dim",
        Line::Slice { .. } => "stablehlo.slice",
        Line::Concatenate { .. } => "stablehlo.concatenate",
        Line::Dot { .. } => "stablehlo.dot_general",
        Line::TakeRows { .. } | Line::TakeAlong { .. } => "stablehlo.gather",
        Line::PutRows { .. } => "stablehlo.scatter",
        Line::Reduce { .. } => "stablehlo.reduce",
        Line::Sort { .. } => "stablehlo.sort",
        Line::AllReduce(_) => "stablehlo.all_reduce",
        Line::AllGather { .. } => "stablehlo.all_gather",
        Line::AllToAll { .. } => "stablehlo.all_to_all",
        Line::Call { .. } => "func.call",
    }
}

// ---------------------------------------------------------------- Attributes and bodies
spec fn all_below(all: Seq<usize>, n: int) -> bool {
    forall|i: int| 0 <= i < all.len() ==> (#[trigger] all[i]) < n
}

spec fn starts_fit(starts: Seq<u64>, shape: Seq<u64>) -> bool {
    starts.len() == shape.len() && forall|d: int|
        0 <= d < starts.len() ==> #[trigger] starts[d] + shape[d] <= u64::MAX
}

/// The dimensions of both can be counted together.
spec fn places_fit(t: ProgramText, x: usize, at: usize) -> bool {
    &&& x < t.values@.len() && at < t.values@.len()
    &&& shape_of(t, at as int).len() + shape_of(t, x as int).len() < u64::MAX
}

/// What the writing of the line at `v` needs beside: its lists have the lengths that they are
/// written by.
spec fn can_be_written(t: ProgramText, v: int) -> bool {
    let n = t.values@.len();
    match t.values@[v].line {
        Line::Slice { starts, .. } => starts_fit(starts@, shape_of(t, v)),
        Line::Dot { x, .. } | Line::Reduce { x, .. } | Line::AllReduce(x) => x < n,
        Line::TakeRows { x, at } | Line::PutRows { x, at, .. } => places_fit(t, x, at),
        Line::TakeAlong { x, .. } => x < n && 0 < shape_of(t, x as int).len() < u64::MAX,
        Line::Sort { xs } => 0 < xs@.len() && all_below(xs@, n as int) && 0 < shape_of(
            t,
            xs@[0] as int,
        ).len(),
        _ => true,
    }
}

fn all_chips_of(chips: u64) -> (r: Vec<u8>)
    ensures
        r@ == all_chips(chips as nat),
{
    fill(
        "replica_groups = dense<[[$]]> : tensor<1x$xi64>",
        Holes::none().with(numbers_of(&run_of(0, chips))).with(number_of(chips)),
    )
}

fn folding_of(by: &str, e: Element) -> (r: Vec<u8>)
    ensures
        r@ == folding(b(by), e),
{
    fill(
        " ({\n  ^bb0(%a: $, %b: $):\n    %c = \"stablehlo.$\"(%a, %b) : ($, $) -> $\n    \"stablehlo.return\"(%c) : ($) -> ()\n  })",
        Holes::none().with(one_of(e)).with(one_of(e)).word(by).with(one_of(e)).with(one_of(e)).with(
            one_of(e),
        ).with(one_of(e)),
    )
}

fn pairs_of(t: &ProgramText, xs: &Vec<usize>) -> (r: Vec<u8>)
    requires
        all_below(xs@, t.values@.len() as int),
    ensures
        r@ == commas(each_pair(*t, xs@)),
{
    let (mut parts, mut i) = (Holes::none(), 0usize);
    while i < xs.len()
        invariant
            i <= xs@.len(),
            all_below(xs@, t.values@.len() as int),
            parts@ == each_pair(*t, xs@).take(i as int),
        decreases xs@.len() - i,
    {
        let (e, n) = (t.values[xs[i]].element, i as u64);
        let own = Holes::none().with(number_of(n)).with(one_of(e));
        parts = parts.with(fill("%a$: $, %b$: $", own.with(number_of(n)).with(one_of(e))));
        i += 1;
        assert(parts@ =~= each_pair(*t, xs@).take(i as int));
    }
    assert(parts@ =~= each_pair(*t, xs@));
    joined(parts)
}

fn take_rows_inside_of(t: &ProgramText, v: usize) -> (r: Vec<u8>)
    requires
        v < t.values@.len(),
        value_fits(*t, v as int),
        can_be_written(*t, v as int),
        t.values@[v as int].line is TakeRows,
    ensures
        r@ == inside(*t, v as int),
{
    let own = Holes::none();
    match &t.values[v].line {
        Line::TakeRows { x, at } => {
            let (all, places) = (&t.values[*x].shape, &t.values[*at].shape);
            let (front, k) = ((places.len() - 1) as u64, places[places.len() - 1]);
            let first = run_of(0, k);
            fill(
                " <{dimension_numbers = #stablehlo.gather<offset_dims = [$], collapsed_slice_dims = [$], start_index_map = [$], index_vector_dim = $>, slice_sizes = $, indices_are_sorted = false}>",
                own.with(numbers_of(&run_of(front, all.len() as u64 - k))).with(
                    numbers_of(&first),
                ).with(numbers_of(&first)).with(number_of(front)).with(array_of(&sizes_of(all, k))),
            )
        },
        _ => bytes(""),
    }
}

fn take_along_inside_of(t: &ProgramText, v: usize) -> (r: Vec<u8>)
    requires
        v < t.values@.len(),
        value_fits(*t, v as int),
        can_be_written(*t, v as int),
        t.values@[v as int].line is TakeAlong,
    ensures
        r@ == inside(*t, v as int),
{
    let own = Holes::none();
    match &t.values[v].line {
        Line::TakeAlong { x, .. } => {
            let last = (t.values[*x].shape.len() - 1) as u64;
            let first = run_of(0, last);
            fill(
                " <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [$], operand_batching_dims = [$], start_indices_batching_dims = [$], start_index_map = [$], index_vector_dim = $>, slice_sizes = $, indices_are_sorted = false}>",
                own.with(number_of(last)).with(numbers_of(&first)).with(numbers_of(&first)).with(
                    number_of(last),
                ).with(number_of(last + 1)).with(array_of(&ones_of(last + 1))),
            )
        },
        _ => bytes(""),
    }
}

fn put_inside_of(t: &ProgramText, v: usize) -> (r: Vec<u8>)
    requires
        v < t.values@.len(),
        value_fits(*t, v as int),
        can_be_written(*t, v as int),
        t.values@[v as int].line is PutRows,
    ensures
        r@ == inside(*t, v as int),
{
    let own = Holes::none();
    match &t.values[v].line {
        Line::PutRows { x, at, differ, .. } => {
            let (e, axes) = (t.values[*x].element, t.values[*x].shape.len() as u64);
            let places = &t.values[*at].shape;
            let k = places[places.len() - 1];
            let first = run_of(0, k);
            fill(
                " <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [$], inserted_window_dims = [$], scatter_dims_to_operand_dims = [$], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = $}> ({\n  ^bb0(%a: $, %b: $):\n    \"stablehlo.return\"(%b) : ($) -> ()\n  })",
                own.with(numbers_of(&run_of(1, axes - k))).with(numbers_of(&first)).with(
                    numbers_of(&first),
                ).word(truth_word(*differ)).with(one_of(e)).with(one_of(e)).with(one_of(e)),
            )
        },
        _ => bytes(""),
    }
}

fn sort_inside_of(t: &ProgramText, v: usize) -> (r: Vec<u8>)
    requires
        v < t.values@.len(),
        value_fits(*t, v as int),
        can_be_written(*t, v as int),
        t.values@[v as int].line is Sort,
    ensures
        r@ == inside(*t, v as int),
{
    let own = Holes::none();
    match &t.values[v].line {
        Line::Sort { xs } => {
            let first = &t.values[xs[0]];
            let total = if has_floats(first.element) {
                "compare_type = #stablehlo<comparison_type TOTALORDER>, "
            } else {
                ""
            };
            fill(
                " <{dimension = $ : i64, is_stable = true}> ({\n  ^bb0($):\n    %c = \"stablehlo.compare\"(%a0, %b0) <{$comparison_direction = #stablehlo<comparison_direction GT>}> : ($, $) -> tensor<i1>\n    \"stablehlo.return\"(%c) : (tensor<i1>) -> ()\n  })",
                own.with(number_of((first.shape.len() - 1) as u64)).with(pairs_of(t, xs)).word(
                    total,
                ).with(one_of(first.element)).with(one_of(first.element)),
            )
        },
        _ => bytes(""),
    }
}

fn inside_of(t: &ProgramText, v: usize) -> (r: Vec<u8>)
    requires
        v < t.values@.len(),
        value_fits(*t, v as int),
        can_be_written(*t, v as int),
    ensures
        r@ == inside(*t, v as int),
{
    let (own, it) = (Holes::none(), &t.values[v]);
    match &it.line {
        Line::Constant(n) => fill(
            " <{value = dense<$> : $}>",
            own.with(constant_of(*n, it.element)).with(kind_of(it.element, &it.shape)),
        ),
        Line::Iota { dim } => fill(" <{iota_dimension = $ : i64}>", own.with(number_of(*dim))),
        Line::Compare(by, _, _) => fill(
            " <{comparison_direction = #stablehlo<comparison_direction $>}>",
            own.word(order_word(*by)),
        ),
        Line::Transpose { from, .. } => fill(" <{permutation = $}>", own.with(array_of(from))),
        Line::Broadcast { to, .. } => fill(" <{broadcast_dimensions = $}>", own.with(array_of(to))),
        Line::Slice { starts, .. } => fill(
            " <{start_indices = $, limit_indices = $, strides = $}>",
            own.with(array_of(starts)).with(array_of(&ends_of(starts, &it.shape))).with(
                array_of(&ones_of(starts.len() as u64)),
            ),
        ),
        Line::Concatenate { dim, .. } => fill(
            " <{dimension = $ : i64}>",
            own.with(number_of(*dim)),
        ),
        Line::Dot { x, batch_x, batch_y, sum_x, sum_y, .. } => {
            let precision = if matches!(t.values[*x].element, Element::F32) {
                ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
            } else {
                ""
            };
            fill(
                " <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [$], rhs_batching_dimensions = [$], lhs_contracting_dimensions = [$], rhs_contracting_dimensions = [$]>$}>",
                own.with(numbers_of(batch_x)).with(numbers_of(batch_y)).with(
                    numbers_of(sum_x),
                ).with(numbers_of(sum_y)).word(precision),
            )
        },
        Line::TakeRows { .. } => take_rows_inside_of(t, v),
        Line::TakeAlong { .. } => take_along_inside_of(t, v),
        Line::PutRows { .. } => put_inside_of(t, v),
        Line::Sort { .. } => sort_inside_of(t, v),
        Line::AllReduce(x) => fill(
            " <{$}>$",
            own.with(all_chips_of(t.chips)).with(folding_of("add", t.values[*x].element)),
        ),
        Line::AllGather { dim, .. } => fill(
            " <{all_gather_dim = $ : i64, $}>",
            own.with(number_of(*dim)).with(all_chips_of(t.chips)),
        ),
        Line::AllToAll { concat, split, .. } => fill(
            " <{concat_dimension = $ : i64, $, split_count = $ : i64, split_dimension = $ : i64}>",
            own.with(number_of(*concat)).with(all_chips_of(t.chips)).with(number_of(t.chips)).with(
                number_of(*split),
            ),
        ),
        Line::Call { kernel, .. } => fill(
            " <{callee = @$}>",
            own.with(copied(&t.kernels[*kernel].name)),
        ),
        _ => bytes(""),
    }
}

// ---------------------------------------------------------------- A line
fn copied<T: Copy>(all: &Vec<T>) -> (r: Vec<T>)
    ensures
        r@ == all@,
{
    let (mut own, mut i): (Vec<T>, usize) = (Vec::new(), 0);
    while i < all.len()
        invariant
            i <= all@.len(),
            own@ == all@.take(i as int),
        decreases all@.len() - i,
    {
        own.push(all[i]);
        i += 1;
        assert(own@ =~= all@.take(i as int));
    }
    assert(own@ =~= all@);
    own
}

/// The values that a line reads.
fn reads(line: &Line) -> (r: Vec<usize>)
    ensures
        r@ == operands(*line),
{
    proof {
        reveal(operands);
    }
    let mut all: Vec<usize> = Vec::new();
    match line {
        Line::Argument(_)
        | Line::Part { .. }
        | Line::Constant(_)
        | Line::Iota { .. }
        | Line::ChipIndex => {},
        Line::Convert(x)
        | Line::BitcastConvert(x)
        | Line::IsFinite(x)
        | Line::Unary(_, x)
        | Line::Reshape(x)
        | Line::Barrier(x)
        | Line::AllReduce(x)
        | Line::Transpose { x, .. }
        | Line::Broadcast { x, .. }
        | Line::Slice { x, .. }
        | Line::Reduce { x, .. }
        | Line::AllGather { x, .. }
        | Line::AllToAll { x, .. } => all.push(*x),
        Line::Binary(_, x, y)
        | Line::Compare(_, x, y)
        | Line::Dot { x, y, .. }
        | Line::TakeRows { x, at: y }
        | Line::TakeAlong { x, at: y } => {
            all.push(*x);
            all.push(*y);
        },
        Line::Select(x, y, z) | Line::PutRows { x, at: y, new: z, .. } => {
            all.push(*x);
            all.push(*y);
            all.push(*z);
        },
        Line::Concatenate { xs, .. } | Line::Sort { xs } | Line::Call { xs, .. } => {
            return copied(xs);
        },
    }
    assert(all@ =~= operands(*line));
    all
}

fn given_values(t: &ProgramText, v: usize) -> (r: Vec<usize>)
    requires
        v < t.values@.len(),
        value_fits(*t, v as int),
    ensures
        r@ == given_by(*t, v as int),
        all_below(r@, t.values@.len() as int),
{
    let ghost n = t.values.len();
    let many = results_of(&t.values[v].line);
    let (mut all, mut k): (Vec<usize>, usize) = (Vec::new(), 0);
    while k < many
        invariant
            k <= many == given_by(*t, v as int).len(),
            v + many <= n == t.values@.len(),
            all@ == given_by(*t, v as int).take(k as int),
        decreases many - k,
    {
        all.push(v + k);
        k += 1;
        assert(all@ =~= given_by(*t, v as int).take(k as int));
    }
    assert(all@ =~= given_by(*t, v as int));
    all
}

/// What was checked before anything is written, as one fact.
#[verifier::opaque]
spec fn ready(t: ProgramText) -> bool {
    well_made(t) && all_can_be_written(t)
}

/// The line at `v`, of which `n` lines stand in front.
fn line_of(t: &ProgramText, at: &Vec<u64>, v: usize, n: u64) -> (r: Vec<u8>)
    requires
        ready(*t),
        numbered(*t, at@),
        at@.len() == v < t.values@.len(),
        n == lines_before(*t, v as int),
    ensures
        r@ == line(*t, v as int),
{
    reveal(ready);
    assert(can_be_written(*t, v as int));
    assert(value_fits(*t, v as int));
    let it = &t.values[v].line;
    if matches!(it, Line::Argument(_) | Line::Part { .. }) {
        return bytes("");
    }
    let (xs, many, given) = (reads(it), results_of(it), given_values(t, v));
    let own = Holes::none().with(number_of(n));
    assert(all_below(xs@, v as int));
    if let Line::Reduce { x, by, dims } = it {
        let e = t.values[*x].element;
        proof {
            lemma_start(*by, e);
        }
        let from = match start_of(*by, e) {
            Some(n) => constant_of(n, e),
            None => bytes(""),
        };
        return fill(
            "  %i$ = \"stablehlo.constant\"() <{value = dense<$> : $}> : () -> $\n  %v$ = \"stablehlo.reduce\"($, %i$) <{dimensions = $}>$ : ($, $) -> $\n",
            own.with(from).with(one_of(e)).with(one_of(e)).with(number_of(n)).with(
                names_of(t, at, &xs),
            ).with(number_of(n)).with(array_of(dims)).with(folding_of(fold_word(*by), e)).with(
                kinds_of(t, &xs),
            ).with(one_of(e)).with(kinds_of(t, &given)),
        );
    }
    if many == 1 {
        fill(
            "  %v$ = \"$\"($)$ : ($) -> $\n",
            own.word(operation_word(it)).with(names_of(t, at, &xs)).with(inside_of(t, v)).with(
                kinds_of(t, &xs),
            ).with(kinds_of(t, &given)),
        )
    } else {
        fill(
            "  %v$:$ = \"$\"($)$ : ($) -> ($)\n",
            own.with(number_of(many as u64)).word(operation_word(it)).with(
                names_of(t, at, &xs),
            ).with(inside_of(t, v)).with(kinds_of(t, &xs)).with(kinds_of(t, &given)),
        )
    }
}

/// Every piece of every line can be written.
spec fn all_can_be_written(t: ProgramText) -> bool {
    forall|v: int| 0 <= v < t.values@.len() ==> #[trigger] can_be_written(t, v)
}

// ---------------------------------------------------------------- The whole
fn arguments_of(t: &ProgramText) -> (r: Vec<u8>)
    requires
        t.into@.len() <= t.values@.len(),
    ensures
        r@ == commas(each_argument(*t)),
{
    let (mut parts, mut n) = (Holes::none(), 0usize);
    while n < t.into.len()
        invariant
            n <= t.into@.len() <= t.values@.len(),
            parts@ == each_argument(*t).take(n as int),
        decreases t.into@.len() - n,
    {
        let it = &t.values[n];
        let own = Holes::none().with(number_of(n as u64)).with(kind_of(it.element, &it.shape));
        parts =
        parts.with(
            match t.into[n] {
                Some(result) => fill(
                    "%arg$: $ {tf.aliasing_output = $ : i32}",
                    own.with(number_of(result)),
                ),
                None => fill("%arg$: $", own),
            },
        );
        n += 1;
        assert(parts@ =~= each_argument(*t).take(n as int));
    }
    assert(parts@ =~= each_argument(*t));
    joined(parts)
}

/// The line at `v` behind those before it; then how many there are.
fn one_more_line(t: &ProgramText, all: &mut Vec<u8>, at: &mut Vec<u64>, v: usize, n: u64) -> (r:
    u64)
    requires
        v < t.values@.len() && ready(*t),
        old(at)@.len() == v && numbered(*t, old(at)@),
        n == lines_before(*t, v as int) && n <= v,
        old(all)@ == lines(*t, v as nat),
    ensures
        final(at)@.len() == v + 1 && numbered(*t, final(at)@),
        r == lines_before(*t, v + 1) && r <= v + 1,
        final(all)@ == lines(*t, (v + 1) as nat),
{
    assert(v < t.values.len());
    let own = line_of(t, at, v, n);
    add(all, own.as_slice());
    at.push(n);
    if v >= t.into.len() && !matches!(t.values[v].line, Line::Part { .. }) {
        n + 1
    } else {
        n
    }
}

/// All lines; and of each value how many stand before it.
fn lines_of(t: &ProgramText) -> (r: (Vec<u8>, Vec<u64>))
    requires
        ready(*t),
    ensures
        r.0@ == lines(*t, t.values@.len()),
        numbered(*t, r.1@) && r.1@.len() == t.values@.len(),
{
    let (mut all, mut at): (Vec<u8>, Vec<u64>) = (Vec::new(), Vec::new());
    let (mut v, mut n): (usize, u64) = (0, 0);
    assert(all@ =~= lines(*t, 0));
    while v < t.values.len()
        invariant
            v <= t.values@.len(),
            ready(*t),
            at@.len() == v,
            numbered(*t, at@),
            n == lines_before(*t, v as int) && n <= v,
            all@ == lines(*t, v as nat),
        decreases t.values@.len() - v,
    {
        n = one_more_line(t, &mut all, &mut at, v, n);
        v += 1;
    }
    (all, at)
}

fn kernels_of(all: &Vec<ExternalKernel>) -> (r: Vec<u8>)
    ensures
        r@ == kernels(all@),
{
    let (mut own, mut i): (Vec<u8>, usize) = (Vec::new(), 0);
    assert(own@ =~= kernels(all@.take(0)));
    while i < all.len()
        invariant
            i <= all@.len(),
            own@ == kernels(all@.take(i as int)),
        decreases all@.len() - i,
    {
        proof {
            lemma_next(all@, i as int);
        }
        add(&mut own, all[i].text.as_slice());
        add(&mut own, bytes("\n").as_slice());
        i += 1;
    }
    assert(all@.take(i as int) =~= all@);
    own
}

/// **The bytes of a list**, or the value at which it is not well made.
pub fn print(t: &ProgramText) -> (r: Result<Vec<u8>, usize>)
    ensures
        r matches Ok(all) ==> all@ == bytes_of(*t) && well_made(*t),
{
    is_well_made(t)?;
    proof {
        reveal(ready);
    }
    let (lines, at) = lines_of(t);
    Ok(
        fill(
            "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = $ : i32} {\nfunc.func public @main($) -> ($) {\n$  \"func.return\"($) : ($) -> ()\n}\n$}\n",
            Holes::none().with(number_of(t.chips)).with(arguments_of(t)).with(
                kinds_of(t, &t.results),
            ).with(lines).with(names_of(t, &at, &t.results)).with(kinds_of(t, &t.results)).with(
                kernels_of(&t.kernels),
            ),
        ),
    )
}

// ---------------------------------------------------------------- The kernels
fn same(x: &Vec<u8>, y: &Vec<u8>) -> (r: bool)
    ensures
        r ==> x@ == y@,
{
    if x.len() != y.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x@.len() == y@.len(),
            forall|k: int| 0 <= k < i ==> x@[k] == y@[k],
        decreases x@.len() - i,
    {
        if x[i] != y[i] {
            return false;
        }
        i += 1;
    }
    assert(x@ =~= y@);
    true
}

fn is_known(own: &ExternalKernel, known: &Vec<ExternalKernel>) -> (r: bool)
    ensures
        r ==> is_listed(*own, known@),
{
    let mut j: usize = 0;
    while j < known.len()
        invariant
            j <= known@.len(),
        decreases known@.len() - j,
    {
        if same(&known[j].name, &own.name) && same(&known[j].text, &own.text) {
            assert(known@[j as int].name@ == own.name@);
            return true;
        }
        j += 1;
    }
    false
}

/// Each kernel of the text is on the list, or the number of one that is not.
pub fn are_known(t: &ProgramText, known: &Vec<ExternalKernel>) -> (r: Result<(), usize>)
    ensures
        r is Ok ==> kernels_known(*t, known@),
{
    let mut k: usize = 0;
    while k < t.kernels.len()
        invariant
            k <= t.kernels@.len(),
            forall|i: int| 0 <= i < k ==> is_listed(#[trigger] t.kernels@[i], known@),
        decreases t.kernels@.len() - k,
    {
        if !is_known(&t.kernels[k], known) {
            return Err(k);
        }
        k += 1;
    }
    Ok(())
}

} // verus!
