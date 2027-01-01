//! Which numbers a contract's codecs are, by their names in its table, and which of a program's
//! arrays may hold them. The table is the policy's; that the library linked at the start reads a
//! named format as the name says is the library's own to show (`lemma_format_of`).
use crate::builder::same_element;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::ir::{is_float, Element};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::width, wire::read_word_kind};
#[cfg(verus_keep_ghost)]
use crate::proofs::words::word_in;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_schema::data::{RegisteredSpecWire, WordKindWire};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecId;
use vstd::prelude::*;

verus! {

/// The codec named `id` is of numbers of type `e`.
// verus-lint: allow(no-new-open-spec): the names are a part of a statement, which a reader has to see
pub open spec fn names_format(id: Seq<char>, e: Element) -> bool {
    ||| id == "coral/bf16"@ && e is Bf16
    ||| id == "coral/f32"@ && e is F32
    ||| id == "coral/i32"@ && e is I32
    ||| id == "coral/u32"@ && e is U32
    ||| id == "coral/i64"@ && e is I64
    ||| id == "coral/u8"@ && e is U8
    ||| id == "coral/fp8-e4m3"@ && e is F8E4M3Fn
}

/// The type of the numbers that the codec named `id` is of.
fn format_named(id: &str) -> (r: Option<Element>)
    ensures
        match r {
            Some(e) => names_format(id@, e),
            None => forall|e: Element| !names_format(id@, e),
        },
{
    if same_text(id, "coral/bf16") {
        Some(Element::Bf16)
    } else if same_text(id, "coral/f32") {
        Some(Element::F32)
    } else if same_text(id, "coral/i32") {
        Some(Element::I32)
    } else if same_text(id, "coral/u32") {
        Some(Element::U32)
    } else if same_text(id, "coral/i64") {
        Some(Element::I64)
    } else if same_text(id, "coral/u8") {
        Some(Element::U8)
    } else if same_text(id, "coral/fp8-e4m3") {
        Some(Element::F8E4M3Fn)
    } else {
        None
    }
}

/// The type of the numbers of codec `n`.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn format_of(codecs: &Vec<RegisteredSpecWire>, n: u64) -> (r: Option<Element>)
    ensures
        r matches Some(e) ==> n < codecs@.len() && names_format(codecs@[n as int].id@, e),
{
    if n < codecs.len() as u64 {
        format_named(codecs[n as usize].id.as_str())
    } else {
        None
    }
}

/// The table has a row of numbers of type `e`.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
#[verifier::opaque]
pub open spec fn has_row_of(codecs: Seq<RegisteredSpecWire>, e: Element) -> bool {
    exists|n: int| 0 <= n < codecs.len() && #[trigger] names_format(codecs[n].id@, e)
}

/// Whether the table has a row of the numbers of a chip's own 8-bit float.
pub(crate) fn has_code_row(codecs: &[RegisteredSpecWire]) -> (r: bool)
    ensures
        r ==> has_row_of(codecs@, Element::F8E4M3Fn),
{
    let mut n: usize = 0;
    while n < codecs.len()
        invariant
            n <= codecs@.len(),
        decreases codecs@.len() - n,
    {
        if same_text(codecs[n].id.as_str(), "coral/fp8-e4m3") {
            proof {
                assert(names_format(codecs@[n as int].id@, Element::F8E4M3Fn));
                reveal(has_row_of);
            }
            return true;
        }
        n += 1;
    }
    false
}

/// Whether the table has a row of f32 numbers.
pub(crate) fn has_f32_row(codecs: &[RegisteredSpecWire]) -> (r: bool)
    ensures
        r ==> has_row_of(codecs@, Element::F32),
{
    let mut n: usize = 0;
    while n < codecs.len()
        invariant
            n <= codecs@.len(),
        decreases codecs@.len() - n,
    {
        if same_text(codecs[n].id.as_str(), "coral/f32") {
            proof {
                assert(names_format(codecs@[n as int].id@, Element::F32));
                reveal(has_row_of);
            }
            return true;
        }
        n += 1;
    }
    false
}

/// No two rows of the table are of one format that a program has.
// verus-lint: allow(no-new-open-spec): the words of a condition, which a reader has to see
#[verifier::opaque]
pub open spec fn one_row_each(codecs: Seq<RegisteredSpecWire>) -> bool {
    forall|i: int, j: int, e: Element|
        0 <= i < codecs.len() && 0 <= j < codecs.len() && #[trigger] names_format(codecs[i].id@, e)
            && #[trigger] names_format(codecs[j].id@, e) ==> i == j
}

/// Row `i` is the only one of its format.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn is_only_row(codecs: &Vec<RegisteredSpecWire>, i: usize) -> (r: bool)
    requires
        i < codecs.len(),
    ensures
        r ==> forall|j: int, e: Element|
            0 <= j < codecs@.len() && names_format(codecs@[i as int].id@, e)
                && #[trigger] names_format(codecs@[j].id@, e) ==> j == i,
{
    let own = codecs[i].id.as_str();
    if format_named(own).is_none() {
        return true;
    }
    let mut j = 0;
    while j < codecs.len()
        invariant
            j <= codecs.len() && i < codecs.len() && own@ == codecs@[i as int].id@,
            forall|k: int| 0 <= k < j && k != i ==> (#[trigger] codecs@[k]).id@ != own@,
        decreases codecs.len() - j,
    {
        if j != i && same_text(codecs[j].id.as_str(), own) {
            return false;
        }
        j += 1;
    }
    proof {
        assert forall|k: int, e: Element|
            0 <= k < codecs@.len() && names_format(own@, e) && #[trigger] names_format(
                codecs@[k].id@,
                e,
            ) implies k == i by {
            lemma_one_name(codecs@[k].id@, own@, e);
        }
    }
    true
}

/// A format has one name.
proof fn lemma_one_name(a: Seq<char>, b: Seq<char>, e: Element)
    requires
        names_format(a, e) && names_format(b, e),
    ensures
        a == b,
{
}

/// **Each format that a program has is one row of the table**: a view of numbers of one type names
/// one codec, whichever unit it is in.
pub(crate) fn has_one_row_each(codecs: &Vec<RegisteredSpecWire>) -> (r: bool)
    ensures
        r ==> one_row_each(codecs@),
{
    let mut i = 0;
    while i < codecs.len()
        invariant
            i <= codecs.len(),
            forall|k: int, j: int, e: Element|
                0 <= k < i && 0 <= j < codecs@.len() && #[trigger] names_format(codecs@[k].id@, e)
                    && #[trigger] names_format(codecs@[j].id@, e) ==> j == k,
        decreases codecs.len() - i,
    {
        if !is_only_row(codecs, i) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(one_row_each);
    }
    true
}

/// The row of each format: what `ByteReading::codec` is for this table.
#[verifier::opaque]
pub(crate) open spec fn row_of_format(codecs: Seq<RegisteredSpecWire>, e: Element) -> CodecId
    decreases codecs.len(),
{
    if codecs.len() == 0 {
        CodecId(0)
    } else if names_format(codecs.last().id@, e) {
        CodecId((codecs.len() - 1) as nat)
    } else {
        row_of_format(codecs.drop_last(), e)
    }
}

/// **The codec that a view names is the row of its format.**
pub(crate) proof fn lemma_row_of_format(codecs: Seq<RegisteredSpecWire>, n: int, e: Element)
    requires
        one_row_each(codecs),
        0 <= n < codecs.len() && names_format(codecs[n].id@, e),
    ensures
        row_of_format(codecs, e) == CodecId(n as nat),
    decreases codecs.len(),
{
    reveal(one_row_each);
    reveal_with_fuel(row_of_format, 1);
    let (short, last) = (codecs.drop_last(), codecs.len() - 1);
    if names_format(codecs[last].id@, e) {
        assert(n == last);
    } else {
        assert(short[n] == codecs[n]);
        assert(one_row_each(short)) by {
            assert forall|i: int, j: int, f: Element|
                0 <= i < short.len() && 0 <= j < short.len() && #[trigger] names_format(
                    short[i].id@,
                    f,
                ) && #[trigger] names_format(short[j].id@, f) implies i == j by {
                assert(short[i] == codecs[i] && short[j] == codecs[j]);
            }
        }
        lemma_row_of_format(short, n, e);
    }
}

/// The bytes of an element.
pub(crate) fn bytes(e: Element) -> (r: u64)
    ensures
        r == width(e),
{
    match e {
        Element::Bool | Element::I8 | Element::U8 | Element::F8E4M3Fn => 1,
        Element::U16 | Element::Bf16 | Element::F16 => 2,
        Element::I32 | Element::U32 | Element::F32 => 4,
        Element::I64 => 8,
    }
}

/// Whether an array of `array` holds numbers of `format`: as they are, or as the integers of their
/// bits. A chip's own 8-bit float is held as it is alone: no result has its bits as integers.
pub(crate) fn holds(array: Element, format: Element) -> (r: bool)
    ensures
        r ==> width(array) == width(format) && (array == format || float_format(format) && (
        array is U16 || array is U32)),
{
    let bits = matches!(array, Element::U16 | Element::U32);
    same_element(array, format) || (bits && is_float(format) && bytes(array) == bytes(format))
}

/// Whether a table of `array` has index words of `kind`.
pub(crate) fn has_words(array: Element, kind: WordKindWire) -> (r: bool)
    ensures
        r ==> word_in(array) == Some(read_word_kind(kind)),
{
    matches!(
        (array, kind),
        (Element::I32, WordKindWire::I32) | (Element::I64, WordKindWire::I64)
    )
}

} // verus!
/// The type of the numbers that a port reads by codec `n`: a format of a program's own, or one that
/// says of a plain integer between which bounds it is a number. An array holds such integers as it
/// holds the plain ones, and what reads them may take them for that: of an integer outside the
/// bounds the contract gives nothing any value. **It is no name of the plain format**: the table
/// may have a row of each, and no output is written in it.
pub(super) fn format_read(codecs: &Vec<RegisteredSpecWire>, n: u64) -> Option<Element> {
    format_of(codecs, n).or_else(|| {
        let row = codecs.get(usize::try_from(n).ok()?)?;
        let (format, most) = match row.id.as_str() {
            "coral/u8-within" => (Element::U8, u64::from(u8::MAX)),
            "coral/i64-within" => (Element::I64, i64::MAX as u64),
            _ => return None,
        };
        matches!(row.attributes[..], [from, to] if from <= to && to <= most).then_some(format)
    })
}

/// **Whether numbers of codec `n` may lie as two i32 side by side, the low word first**: integers
/// of 64 bits whose format bounds them between 0 and the greatest i32. A number is then the low
/// word's, where the high word is 0 and the number lies between the bounds; else the contract has
/// none there and nothing is owed, so a text may leave the high word unread. That word of the
/// array's order is this rule's: no array's type says it.
pub(super) fn is_its_low_half(codecs: &[RegisteredSpecWire], n: u64) -> bool {
    let row = usize::try_from(n).ok().and_then(|n| codecs.get(n));
    row.is_some_and(|row| {
        row.id == "coral/i64-within"
            && matches!(row.attributes[..], [from, to] if from <= to && to <= i32::MAX as u64)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A number of 64 bits is its low half where its format says so**: the bounds of 256 experts
    /// do, and the greatest i32; one more does not, nor a plain i64, whose high half may be
    /// anything.
    #[test]
    fn a_bound_says_that_the_high_half_is_0() {
        let row = |id: &str, words: &[u64]| RegisteredSpecWire {
            id: id.into(),
            attributes: words.to_vec(),
        };
        let most = i32::MAX as u64;
        let codecs = [
            row("coral/i64-within", &[0, 255]),
            row("coral/i64-within", &[0, most]),
            row("coral/i64-within", &[0, most + 1]),
            row("coral/i64", &[]),
            row("coral/i64-within", &[3, 2]),
            row("coral/u8-within", &[0, 255]),
        ];
        let read: Vec<_> = (0..7).map(|n| is_its_low_half(&codecs, n)).collect();
        assert_eq!(read, [true, true, false, false, false, false, false]);
    }

    /// **A format with bounds is read as its plain one, and stands beside it in the table**; one
    /// whose words are no bounds is unknown, and none of them is a format that an output has.
    #[test]
    fn integers_with_bounds_are_read_as_integers() {
        let row = |id: &str, words: &[u64]| RegisteredSpecWire {
            id: id.into(),
            attributes: words.to_vec(),
        };
        let codecs = vec![
            row("coral/u8", &[]),
            row("coral/u8-within", &[118, 129]),
            row("coral/i64", &[]),
            row("coral/i64-within", &[0, 255]),
            row("coral/u8-within", &[129, 118]),
            row("coral/u8-within", &[0, 256]),
            row("coral/i64-within", &[3]),
            row("coral/i32-within", &[0, 1]),
        ];
        let read: Vec<_> = (0..9).map(|n| format_read(&codecs, n)).collect();
        let (bytes, words) = (Some(Element::U8), Some(Element::I64));
        let wanted = [bytes, bytes, words, words, None, None, None, None, None];
        assert_eq!(read, wanted);
        let own: Vec<_> = (0..9).map(|n| format_of(&codecs, n)).collect();
        assert_eq!(own.iter().flatten().count(), 2);
        assert!(has_one_row_each(&codecs[..4].to_vec()));
    }

    /// **A stored byte is a format of its own**, by the name that the library has for it: an array
    /// of bytes holds it and no other one does, and an array of bytes holds no wider number. A name
    /// that the table does not know stays unknown.
    #[test]
    fn a_byte_is_a_format() {
        let row = |id: &str| RegisteredSpecWire {
            id: id.into(),
            attributes: vec![],
        };
        let codecs = vec![row("coral/bf16"), row("coral/u8"), row("coral/ue8m0")];
        assert_eq!(format_of(&codecs, 1), Some(Element::U8));
        assert_eq!((format_of(&codecs, 2), format_of(&codecs, 3)), (None, None));
        assert!(has_one_row_each(&codecs));
        assert!(!has_one_row_each(&vec![row("coral/u8"), row("coral/u8")]));
        let arrays = [
            Element::U8,
            Element::I8,
            Element::F8E4M3Fn,
            Element::U16,
            Element::Bf16,
            Element::I32,
            Element::U32,
        ];
        let of = |array: &&Element| holds(**array, Element::U8);
        assert_eq!(arrays.iter().filter(of).collect::<Vec<_>>(), [&Element::U8]);
        let wide = [Element::Bf16, Element::F32, Element::I32, Element::I64];
        assert!(wide.iter().all(|format| !holds(Element::U8, *format)));
    }
}
