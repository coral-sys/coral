//! **What is held, for proofs** ([`HeldView`]): the parts of an owner's view that no call of the
//! driver changes by itself. And what it means that a value is right by the array that it holds.
//!
//! That an array is in one place alone needs no sentence here. An array has no `Clone`, so what
//! left its value is nowhere else.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(dead_code, reason = "the words of proofs, read by Verus only")
)]
use super::super::ids::DeviceValue;
#[cfg(verus_keep_ghost)]
use super::super::line::BegunView;
use super::super::line::LineView;
#[cfg(verus_keep_ghost)]
use super::super::view::OwnerView;
use super::super::view::{LoadedView, ValueView};
#[cfg(verus_keep_ghost)]
use super::{RunBegun, Contents, HeldProgram, HeldReading, OwnedValue};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::ProgramParameter;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::{size_of, ArrayKind, CallMade, ChipBytes, HoldsBytes};
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// A read-back whose bytes nobody took.
pub ghost struct ReadView {
    /// Its number.
    pub number: nat,
    /// The driver's call that brings them.
    pub call: int,
    /// How many come.
    pub bytes: nat,
}

/// **All that a live owner holds.**
pub ghost struct HeldView {
    /// The open device whose events and readings these are.
    pub device: Loc,
    /// How many chips it has.
    pub chips: int,
    /// The values.
    pub values: IMap<DeviceValue, ValueView>,
    /// The values that hold an array of the device.
    pub on_chip: ISet<DeviceValue>,
    /// The programs, by their places.
    pub programs: Seq<LoadedView>,
    /// The one line of ends.
    pub line: LineView,
    /// The read-backs whose bytes nobody took.
    pub reads: Seq<ReadView>,
}

impl HeldView {
    /// The values whose bytes only the host has.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn on_host(self) -> ISet<DeviceValue> {
        ISet::new(
            |x: DeviceValue|
                self.values.contains_key(x) && self.values[x].bytes is Some
                    && !self.on_chip.contains(x),
        )
    }

    /// The driver's call of each read-back, by its number.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn read_calls(self) -> IMap<nat, int> {
        calls_of(self.reads)
    }

    /// The owner that holds this, with a driver that got `calls`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn owner(self, live: bool, calls: Seq<CallMade>) -> OwnerView {
        OwnerView {
            live,
            chips: self.chips,
            values: self.values,
            programs: self.programs,
            calls,
            line: self.line.line,
            reads: self.read_calls(),
        }
    }
}

/// The bytes that a value of kind `k` has by what it holds.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): what an array holds
pub open spec fn bytes_in<A: HoldsBytes>(c: Contents<A>, k: ArrayKind) -> Option<Seq<u8>> {
    match c {
        Contents::Nothing => None,
        Contents::Host(host) => Some(host.bytes_of(size_of(k))),
        Contents::Device { array, .. } => Some(array.holds().bytes),
    }
}

/// **What a value of chip `chip` and kind `k` holds is right**: an array lies on that chip and is
/// of that kind, and bytes are as many as the kind has.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn contents_ok<A: HoldsBytes>(c: Contents<A>, chip: int, k: ArrayKind) -> bool {
    &&& bytes_in(c, k) matches Some(bytes) ==> bytes.len() == size_of(k)
    &&& c matches Contents::Device { array, .. } ==> array.holds() == (ChipBytes {
        chip,
        kind: k,
        bytes: array.holds().bytes,
    })
}

/// A value as the owner's view has it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn value_view<A: HoldsBytes>(v: OwnedValue<A>) -> ValueView {
    ValueView { chip: v.chip as int, kind: v.of.kind(), bytes: bytes_in(v.contents, v.of.kind()) }
}

/// A value is right: its chip is there, its size is its type's, and so is what it holds.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn value_ok<A: HoldsBytes>(v: OwnedValue<A>, chips: int) -> bool {
    &&& 0 <= v.chip < chips
    &&& v.bytes == size_of(v.of.kind())
    &&& contents_ok(v.contents, v.chip as int, v.of.kind())
}

/// A program as the owner's view has it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn loaded_view<D: ProgramDriver>(p: HeldProgram<D::Program>) -> LoadedView {
    LoadedView {
        file: D::file(&p.loaded),
        takes: p.signature.kinds().inputs,
        gives: p.signature.kinds().outputs,
        donated: p.signature.inputs@.map_values(|of: ProgramParameter| of.donated),
    }
}

/// The signature that is kept is the program's.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn program_ok<D: ProgramDriver>(p: HeldProgram<D::Program>) -> bool {
    p.signature.kinds() == D::takes_and_gives(&p.loaded)
}

/// Something that runs, as the line has it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn begun_view<D: ProgramDriver>(b: RunBegun<D>) -> BegunView {
    BegunView { number: b.number as nat, call: D::call_of(&b.event) }
}

/// A read-back as it is held.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn read_view<D: ProgramDriver>(r: HeldReading<D>) -> ReadView {
    ReadView { number: r.number as nat, call: D::read_by(&r.reading), bytes: r.bytes as nat }
}

/// The line with the next number, given behind `calls` calls of the driver.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn numbered(l: LineView, calls: int) -> LineView {
    LineView { last: l.last + 1, line: l.line.insert(l.last + 1, calls), ..l }
}

/// The line when something began, with the next number, given behind `calls` calls of the driver:
/// `call` is its own.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn begun_too(l: LineView, calls: int, call: int) -> LineView {
    LineView { begun: l.begun.push(BegunView { number: l.last + 1, call }), ..numbered(l, calls) }
}

/// The driver's call of each read-back, by its number.
#[verifier::opaque]
pub open spec fn calls_of(reads: Seq<ReadView>) -> IMap<nat, int>
    decreases reads.len(),
{
    if reads.len() == 0 {
        IMap::empty()
    } else {
        calls_of(reads.drop_last()).insert(reads.last().number, reads.last().call)
    }
}

/// No two read-backs have one number.
#[verifier::opaque]
pub open spec fn reads_apart(reads: Seq<ReadView>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < reads.len() ==> (#[trigger] reads[i]).number != (#[trigger] reads[j]).number
}

/// Read-back `i` is in the map under its number.
pub proof fn lemma_read_at(reads: Seq<ReadView>, i: int)
    requires
        reads_apart(reads),
        0 <= i < reads.len(),
    ensures
        calls_of(reads).contains_key(reads[i].number),
        calls_of(reads)[reads[i].number] == reads[i].call,
    decreases reads.len(),
{
    reveal(calls_of);
    if i < reads.len() - 1 {
        let less = reads.drop_last();
        reveal(reads_apart);
        assert(less[i] == reads[i]);
        assert(reads[i].number != reads[reads.len() - 1].number);
        lemma_read_at(less, i);
    }
}

/// A number that no read-back has is not in the map.
pub proof fn lemma_no_read(reads: Seq<ReadView>, n: nat)
    requires
        forall|i: int| 0 <= i < reads.len() ==> (#[trigger] reads[i]).number != n,
    ensures
        !calls_of(reads).contains_key(n),
{
    if calls_of(reads).contains_key(n) {
        let i = lemma_read_of(reads, n);
        assert(reads[i].number != n);
    }
}

/// Each number of the map is that of a read-back.
proof fn lemma_read_of(reads: Seq<ReadView>, n: nat) -> (i: int)
    requires
        calls_of(reads).contains_key(n),
    ensures
        0 <= i < reads.len(),
        reads[i].number == n,
    decreases reads.len(),
{
    reveal(calls_of);
    if reads.last().number == n {
        reads.len() - 1
    } else {
        let i = lemma_read_of(reads.drop_last(), n);
        assert(reads.drop_last()[i] == reads[i]);
        i
    }
}

/// One more read-back.
pub proof fn lemma_read_more(reads: Seq<ReadView>, r: ReadView)
    requires
        reads_apart(reads),
        forall|i: int| 0 <= i < reads.len() ==> (#[trigger] reads[i]).number != r.number,
    ensures
        reads_apart(reads.push(r)),
        calls_of(reads.push(r)) == calls_of(reads).insert(r.number, r.call),
{
    let more = reads.push(r);
    let had = calls_of(reads).insert(r.number, r.call);
    assert(reads_apart(more)) by {
        reveal(reads_apart);
    }
    assert forall|n: nat| #[trigger] had.contains_key(n) implies calls_of(more).contains_key(n)
        && calls_of(more)[n] == had[n] by {
        if n == r.number {
            lemma_read_at(more, reads.len() as int);
        } else {
            let i = lemma_read_of(reads, n);
            lemma_read_at(reads, i);
            assert(more[i] == reads[i]);
            lemma_read_at(more, i);
        }
    }
    assert forall|n: nat| #[trigger] calls_of(more).contains_key(n) implies had.contains_key(n) by {
        let i = lemma_read_of(more, n);
        if i < reads.len() {
            assert(more[i] == reads[i]);
            lemma_read_at(reads, i);
        }
    }
    assert(calls_of(more) =~= had);
}

/// Read-back `at` was taken: the last one has its place.
pub proof fn lemma_read_out(reads: Seq<ReadView>, at: int)
    requires
        reads_apart(reads),
        0 <= at < reads.len(),
    ensures
        reads_apart(reads.update(at, reads.last()).drop_last()),
        calls_of(reads.update(at, reads.last()).drop_last()) == calls_of(reads).remove(
            reads[at].number,
        ),
{
    let less = reads.update(at, reads.last()).drop_last();
    let had = calls_of(reads).remove(reads[at].number);
    let end = reads.len() - 1;
    assert(forall|i: int|
        0 <= i < less.len() ==> #[trigger] less[i] == reads[if i == at {
            end
        } else {
            i
        }]);
    assert(reads_apart(less)) by {
        reveal(reads_apart);
    }
    assert forall|n: nat| #[trigger] calls_of(less).contains_key(n) implies had.contains_key(n)
        && calls_of(less)[n] == had[n] by {
        let i = lemma_read_of(less, n);
        let j = if i == at {
            end
        } else {
            i
        };
        lemma_read_at(less, i);
        lemma_read_at(reads, j);
        reveal(reads_apart);
        assert(reads[j].number != reads[at].number);
    }
    assert forall|n: nat| #[trigger] had.contains_key(n) implies calls_of(less).contains_key(n) by {
        let j = lemma_read_of(reads, n);
        let i = if j == end {
            at
        } else {
            j
        };
        assert(less[i] == reads[j]);
        lemma_read_at(less, i);
    }
    assert(calls_of(less) =~= had);
}

} // verus!
