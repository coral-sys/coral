//! **What a driver is given and gives**: arrays of one chip, programs with what they take and give,
//! arguments and results.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_backend_compiled_model::calls::ArrayKind;
pub use coral_backend_compiled_model::calls::HoldsBytes;
pub use coral_plan_schema::program::ElementWire as Element;
pub use variants::ProgramArgument;
use vstd::prelude::*;

verus! {

/// The same of a format of floats. Of no other is anything said.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn format_of_float(e: Element) -> (nat, nat) {
    match e {
        Element::F8E4M3Fn => (7, 1),
        Element::Bf16 => (8, 2),
        Element::F16 => (9, 2),
        Element::F32 => (10, 4),
        _ => arbitrary(),
    }
}

/// **The number of a format, and the bytes of one element of it**, as `ArrayKind` has them. The
/// numbers are those of the cases in their order.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn format_of(e: Element) -> (nat, nat) {
    match e {
        Element::Bool => (0, 1),
        Element::I8 => (1, 1),
        Element::I32 => (2, 4),
        Element::I64 => (3, 8),
        Element::U8 => (4, 1),
        Element::U16 => (5, 2),
        Element::U32 => (6, 4),
        _ => format_of_float(e),
    }
}

/// What an array is: its elements' format, and its lengths, the slowest-running first. As host
/// bytes it is dense, the last length running fastest, each element with its lowest byte first.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArrayType {
    /// The format.
    pub element: Element,
    /// The lengths. Empty: one element.
    pub dims: Vec<u64>,
}

impl ArrayType {
    /// The same for proofs.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn kind(&self) -> ArrayKind {
        ArrayKind {
            element: format_of(self.element).0,
            width: format_of(self.element).1,
            dims: self.dims@.map_values(|n: u64| n as nat),
        }
    }
}

impl ArrayType {
    /// Its bytes on the host. `None` when they do not fit the number.
    pub fn bytes(&self) -> (r: Option<u64>)
        ensures
            r matches Some(n) ==> n == size_of(self.kind()),
    {
        let mut n = width_of(self.element);
        let ghost of = self.kind();
        let mut at = 0;
        assert(of.dims.take(0) =~= Seq::empty());
        while at < self.dims.len()
            invariant
                at <= self.dims@.len(),
                of == self.kind(),
                n == size_of(ArrayKind { dims: of.dims.take(at as int), ..of }),
            decreases self.dims@.len() - at,
        {
            proof {
                let had = ArrayKind { dims: of.dims.take(at as int), ..of };
                lemma_one_more_length(had, of.dims[at as int]);
                assert(of.dims.take(at + 1) =~= had.dims.push(of.dims[at as int]));
            }
            n = n.checked_mul(self.dims[at])?;
            at += 1;
        }
        assert(of.dims.take(of.dims.len() as int) =~= of.dims);
        Some(n)
    }
}

impl ArrayType {
    /// Whether both are arrays of one kind.
    pub fn same_type(&self, other: &ArrayType) -> (r: bool)
        ensures
            r == (self.kind() == other.kind()),
    {
        if number_of(self.element) != number_of(other.element) || self.dims.len()
            != other.dims.len() {
            assert(self.kind().element != other.kind().element || self.kind().dims.len()
                != other.kind().dims.len());
            return false;
        }
        let mut at = 0;
        while at < self.dims.len()
            invariant
                at <= self.dims@.len(),
                self.dims@.len() == other.dims@.len(),
                forall|k: int| 0 <= k < at ==> self.dims@[k] == other.dims@[k],
            decreases self.dims@.len() - at,
        {
            if self.dims[at] != other.dims[at] {
                assert(self.kind().dims[at as int] != other.kind().dims[at as int]);
                return false;
            }
            at += 1;
        }
        assert(self.kind().dims =~= other.kind().dims);
        true
    }
}

/// The number of a format. No two have one number.
pub fn number_of(e: Element) -> (r: u8)
    ensures
        r == format_of(e).0,
{
    match e {
        Element::Bool => 0,
        Element::I8 => 1,
        Element::I32 => 2,
        Element::I64 => 3,
        Element::U8 => 4,
        Element::U16 => 5,
        Element::U32 => 6,
        Element::F8E4M3Fn => 7,
        Element::Bf16 => 8,
        Element::F16 => 9,
        Element::F32 => 10,
    }
}

/// The bytes of one element.
fn width_of(e: Element) -> (r: u64)
    ensures
        r == format_of(e).1,
{
    match e {
        Element::Bool | Element::I8 | Element::U8 | Element::F8E4M3Fn => 1,
        Element::U16 | Element::Bf16 | Element::F16 => 2,
        Element::I32 | Element::U32 | Element::F32 => 4,
        Element::I64 => 8,
    }
}

/// One more length multiplies the bytes by it.
proof fn lemma_one_more_length(k: ArrayKind, d: nat)
    ensures
        size_of(ArrayKind { dims: k.dims.push(d), ..k }) == size_of(k) * d,
{
    let more = k.dims.push(d);
    assert(more.drop_last() =~= k.dims);
    reveal_with_fuel(Seq::fold_left, 2);
}

/// One input of a program, as each chip gets it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramParameter {
    /// What the array is.
    pub of: ArrayType,
    /// Whether the program takes the array for good, to write a result into its memory. The
    /// compiled program decides this, and no caller can.
    pub donated: bool,
}

/// **What a program takes and gives**, in its own order. It is one program for all chips, so the
/// lists are the same for each chip.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProgramSignature {
    /// What it takes.
    pub inputs: Vec<ProgramParameter>,
    /// What it gives.
    pub outputs: Vec<ArrayType>,
}

/// What a program takes and gives on each chip, in its own order, for proofs.
pub ghost struct SignatureView {
    /// What it takes.
    pub inputs: Seq<ArrayKind>,
    /// What it gives.
    pub outputs: Seq<ArrayKind>,
}

impl ProgramSignature {
    /// The same for proofs. Which arrays it takes for good is not in it: nothing is promised of
    /// that.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn kinds(&self) -> SignatureView {
        SignatureView {
            inputs: self.inputs@.map_values(|p: ProgramParameter| p.of.kind()),
            outputs: self.outputs@.map_values(|a: ArrayType| a.kind()),
        }
    }
}

/// **A compiled program as its maker hands it over.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledProgram {
    /// The bytes that the vendor's compiler made.
    pub bytes: Vec<u8>,
    /// Their SHA-256, as the maker wrote it down. A library may load a damaged file without a word,
    /// so whoever reads the file holds it against this: a server's startup, or a program that has
    /// none. The driver does not ask again.
    pub sha256: [u8; 32],
    /// What it takes and gives.
    pub signature: ProgramSignature,
}

/// The arguments of one chip, in the program's order.
#[derive(Debug)]
pub struct ChipArguments<'a, A> {
    /// The arguments.
    pub arguments: Vec<ProgramArgument<'a, A>>,
}

/// Arrays of one chip, in the program's order.
#[derive(Debug)]
pub struct ChipArrays<A> {
    /// The arrays.
    pub arrays: Vec<A>,
}

/// An execution that the device took.
#[derive(Debug)]
pub struct Execution<A, E> {
    /// The results of each chip. A later execution may take them at once. When `done` fails, they
    /// hold nothing that may be read.
    pub outputs: Vec<ChipArrays<A>>,
    /// Is over when every chip has ended.
    pub done: E,
}

/// How a wait with a limit ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waited {
    /// What was waited for is over, and it went well.
    Done,
    /// The limit passed first. It may still run.
    Late,
}

/// What an argument's array holds.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn argument_holds<A: HoldsBytes>(a: ProgramArgument<A>) -> ChipBytes {
    match a {
        ProgramArgument::Donated(x) => x.holds(),
        ProgramArgument::Borrowed(x) => x.holds(),
    }
}

/// What each chip was given.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn given<A: HoldsBytes>(inputs: Seq<ChipArguments<A>>) -> Seq<ChipLists> {
    inputs.map_values(
        |own: ChipArguments<A>|
            ChipLists {
                arrays: own.arguments@.map_values(|a: ProgramArgument<A>| argument_holds(a)),
            },
    )
}

/// What the arrays of each chip hold.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn gave<A: HoldsBytes>(outputs: Seq<ChipArrays<A>>) -> Seq<ChipLists> {
    outputs.map_values(
        |own: ChipArrays<A>| ChipLists { arrays: own.arrays@.map_values(|a: A| a.holds()) },
    )
}

/// The lists of each chip are arrays of that chip, of just these kinds and as long, in this order.
#[verifier::opaque]
pub open spec fn of_kinds(lists: Seq<ChipLists>, chips: int, kinds: Seq<ArrayKind>) -> bool {
    &&& lists.len() == chips
    &&& forall|c: int|
        0 <= c < chips ==> (#[trigger] lists[c]).arrays.len() == kinds.len() && forall|i: int|
            0 <= i < kinds.len() ==> (#[trigger] lists[c].arrays[i]).chip == c
                && lists[c].arrays[i].kind == kinds[i] && lists[c].arrays[i].bytes.len() == size_of(
                kinds[i],
            )
}

/// The arrays that a refused execution gives back are those that were donated, chip by chip, in
/// their order.
#[verifier::opaque]
pub open spec fn came_back<A>(inputs: Seq<ChipArguments<A>>, back: Seq<ChipArrays<A>>) -> bool {
    &&& back.len() == inputs.len()
    &&& forall|c: int|
        0 <= c < inputs.len() ==> (#[trigger] back[c]).arrays@ == donated_of(inputs[c].arguments@)
}

/// The donated arrays among the arguments of a chip, in their order.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn donated_of<A>(all: Seq<ProgramArgument<A>>) -> Seq<A>
    decreases all.len(),
{
    if all.len() == 0 {
        Seq::empty()
    } else {
        match all.last() {
            ProgramArgument::Donated(a) => donated_of(all.drop_last()).push(a),
            ProgramArgument::Borrowed(_) => donated_of(all.drop_last()),
        }
    }
}

} // verus!
/// The enum whose variants carry data, apart so that the lint exception below covers only the
/// accessors that Verus makes for them.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use vstd::prelude::*;

    verus! {

/// One argument of one chip.
#[derive(Debug)]
pub enum ProgramArgument<'a, A> {
    /// The execution takes the array: the program may write its result into the same memory.
    Donated(A),
    /// The execution reads the array and leaves it.
    Borrowed(&'a A),
}

} // verus!
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan's own count of an element's bytes is the one here.
    #[test]
    fn each_element_is_as_wide_as_the_plan_says() {
        use Element::{Bf16, Bool, F16, F32, F8E4M3Fn, I32, I64, I8, U16, U32, U8};
        for element in [Bool, I8, I32, I64, U8, U16, U32, F8E4M3Fn, Bf16, F16, F32] {
            assert_eq!(width_of(element), element.bytes(), "{element:?}");
        }
    }

    /// Equal by the derived comparison and by the checked one are the same, for each two formats
    /// and for other lengths.
    #[test]
    fn two_are_of_one_type_when_format_and_lengths_are_equal() {
        use Element::{Bf16, Bool, F16, F32, F8E4M3Fn, I32, I64, I8, U16, U32, U8};
        let mut all = Vec::new();
        for element in [Bool, I8, I32, I64, U8, U16, U32, F8E4M3Fn, Bf16, F16, F32] {
            for dims in [vec![], vec![2], vec![3], vec![2, 3], vec![3, 2]] {
                all.push(ArrayType { element, dims });
            }
        }
        for a in &all {
            for b in &all {
                assert_eq!(a.same_type(b), a == b, "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn a_length_that_does_not_fit_has_no_bytes() {
        let of = |n| ArrayType {
            element: Element::I32,
            dims: vec![n],
        };
        assert_eq!(of(3).bytes(), Some(12));
        assert_eq!(of(u64::MAX).bytes(), None);
        let one = ArrayType {
            element: Element::Bf16,
            dims: vec![],
        };
        assert_eq!(one.bytes(), Some(2));
    }
}
