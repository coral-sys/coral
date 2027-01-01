//! **What a load and the taking of a read-back's bytes do to the owner** ([`loaded_one`],
//! [`bytes_taken`]).
use coral_backend_compiled_driver::arrays::{ArrayType, ProgramParameter, ProgramSignature};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use super::super::held::state::{lemma_no_read, HeldView, ReadView};
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use super::reads_right;
use vstd::prelude::*;

verus! {

/// Which arguments a program of this signature takes for good.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn taken_for_good(of: ProgramSignature) -> Seq<bool> {
    of.inputs@.map_values(|p: ProgramParameter| p.donated)
}

/// **One more program, and nothing else**: the one of this file, with this signature.
// verus-lint: allow(bytes): a file is named by the bytes of its digest
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn loaded_one(
    v: OwnerView,
    v2: OwnerView,
    file: Seq<u8>,
    of: ProgramSignature,
) -> bool {
    let (takes, gives) = (of.kinds().inputs, of.kinds().outputs);
    let one = LoadedView { file, takes, gives, donated: taken_for_good(of) };
    v2 == (OwnerView { programs: v.programs.push(one), ..v })
}

/// **The bytes `bytes` of the read-back with number `n` were taken**: they are those of the array
/// that its call read, and its end was seen before. Nobody can take them again.
// verus-lint: allow(bytes): what a read-back brought
#[verifier::opaque]
pub open spec fn bytes_taken(
    v: OwnerView,
    v2: OwnerView,
    n: nat,
    bytes: Seq<u8>,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    &&& v.reads.contains_key(n) && v.line.contains_key(n)
    &&& 0 <= v.reads[n] < v.calls.len()
    &&& v.calls[v.reads[n]] matches CallMade::Read { array } && array.bytes == bytes
    &&& ended_below(v2.calls, v.line[n])
    &&& went_on(OwnerView { reads: v.reads.remove(n), ..v }, v2, file_did)
}

/// A number that is not in the line yet is no read-back's.
pub(super) proof fn lemma_no_such_read(calls: Seq<CallMade>, h: HeldView, n: nat)
    requires
        reads_right(calls, h),
        !h.line.line.contains_key(n),
    ensures
        !h.read_calls().contains_key(n),
{
    reveal(reads_right);
    lemma_no_read(h.reads, n);
}

/// **One more read-back**: its call is the one that was just made, and its number stands right
/// behind it.
pub(super) proof fn lemma_one_more_read(
    calls: Seq<CallMade>,
    c: CallMade,
    h: HeldView,
    h2: HeldView,
    one: ReadView,
)
    requires
        reads_right(calls, h),
        c is Read,
        !h.line.line.contains_key(one.number) && one.call == calls.len(),
        h2.reads == h.reads.push(one),
        h2.line.line == h.line.line.insert(one.number, calls.len() as int + 1),
    ensures
        reads_right(calls.push(c), h2),
{
    reveal(reads_right);
    let more = calls.push(c);
    assert forall|j: int| 0 <= j < h2.reads.len() implies {
        let r = #[trigger] h2.reads[j];
        &&& 0 <= r.call < more.len() && more[r.call] is Read
        &&& h2.line.line.contains_key(r.number) && h2.line.line[r.number] == r.call + 1
    } by {
        if j < h.reads.len() {
            let r = h.reads[j];
            assert(more[r.call] == calls[r.call]);
        }
    }
}

/// **The bytes of read-back `at` may be asked for** once its number was seen over: its call is a
/// read, and it has ended.
pub(super) proof fn lemma_read_over(calls: Seq<CallMade>, h: HeldView, at: int)
    requires
        reads_right(calls, h),
        0 <= at < h.reads.len(),
        ended_below(calls, h.line.line[h.reads[at].number]),
    ensures
        0 <= h.reads[at].call < calls.len(),
        calls[h.reads[at].call] is Read,
        call_ended(calls, h.reads[at].call),
{
    reveal(reads_right);
    reveal(ended_below);
    let r = h.reads[at];
    assert(calls[r.call] is Read);
}

/// The read-backs that stay are right without the one that was taken.
pub(super) proof fn lemma_reads_fewer(calls: Seq<CallMade>, h: HeldView, h2: HeldView, at: int)
    requires
        reads_right(calls, h),
        0 <= at < h.reads.len(),
        h2.line == h.line,
        h2.reads == h.reads.update(at, h.reads.last()).drop_last(),
    ensures
        reads_right(calls, h2),
{
    reveal(reads_right);
    assert forall|j: int| 0 <= j < h2.reads.len() implies {
        let r = #[trigger] h2.reads[j];
        &&& 0 <= r.call < calls.len() && calls[r.call] is Read
        &&& h2.line.line.contains_key(r.number) && h2.line.line[r.number] == r.call + 1
    } by {
        let k = if j == at {
            h.reads.len() - 1
        } else {
            j
        };
        assert(h2.reads[j] == h.reads[k]);
    }
}

/// Another copy of an array's type.
fn type_again(of: &ArrayType) -> (r: ArrayType)
    ensures
        r.kind() == of.kind(),
{
    let mut dims: Vec<u64> = Vec::with_capacity(of.dims.len());
    let mut i = 0;
    while i < of.dims.len()
        invariant
            i <= of.dims@.len(),
            dims@ == of.dims@.take(i as int),
        decreases of.dims@.len() - i,
    {
        dims.push(of.dims[i]);
        i += 1;
        assert(dims@ =~= of.dims@.take(i as int));
    }
    assert(of.dims@.take(i as int) =~= of.dims@);
    ArrayType { element: of.element, dims }
}

/// **Another copy of a signature.** The owner keeps the one that a program was loaded by, not the
/// driver's: a driver promises nothing of which arguments a program takes for good.
pub(super) fn signature_again(of: &ProgramSignature) -> (r: ProgramSignature)
    ensures
        r.kinds() == of.kinds(),
        taken_for_good(r) == taken_for_good(*of),
{
    let mut inputs: Vec<ProgramParameter> = Vec::with_capacity(of.inputs.len());
    let mut i = 0;
    while i < of.inputs.len()
        invariant
            i <= of.inputs@.len(),
            inputs@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] inputs@[k]).of.kind() == of.inputs@[k].of.kind()
                    && inputs@[k].donated == of.inputs@[k].donated,
        decreases of.inputs@.len() - i,
    {
        let one = &of.inputs[i];
        inputs.push(ProgramParameter { of: type_again(&one.of), donated: one.donated });
        i += 1;
    }
    let mut outputs: Vec<ArrayType> = Vec::with_capacity(of.outputs.len());
    let mut i = 0;
    while i < of.outputs.len()
        invariant
            i <= of.outputs@.len(),
            outputs@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] outputs@[k]).kind() == of.outputs@[k].kind(),
        decreases of.outputs@.len() - i,
    {
        outputs.push(type_again(&of.outputs[i]));
        i += 1;
    }
    let r = ProgramSignature { inputs, outputs };
    assert(r.kinds().inputs =~= of.kinds().inputs);
    assert(r.kinds().outputs =~= of.kinds().outputs);
    assert(taken_for_good(r) =~= taken_for_good(*of));
    r
}

} // verus!
