//! **What the driver compares before it asks the library, and after**: an execution's arguments
//! with the program's signature, a loaded program with the signature that came with it, and the
//! moves of arrays from one list to another.
use coral_driver_pjrt::client::{LogicalId, OutputType};
#[cfg(verus_keep_ghost)]
use coral_driver_pjrt::library::{number_of, *};
use coral_driver_pjrt::library::{OnDevice, PluginCalls};
use coral_driver_pjrt::BufferType;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::*;
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, ChipArrays, Element, ProgramArgument, ProgramParameter,
    ProgramSignature,
};
use coral_backend_compiled_driver::refusal::{ArgumentWrong, ProgramWrong};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_backend_compiled_model::calls::ArrayKind;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

use crate::objects::TpuArray;

verus! {

/// The binding's word for an element's format.
pub(super) fn buffer_type(element: Element) -> (r: BufferType)
    ensures
        number_of(r) == format_of(element),
{
    proof {
        reveal(number_of);
    }
    match element {
        Element::Bool => BufferType::Pred,
        Element::I8 => BufferType::S8,
        Element::I32 => BufferType::S32,
        Element::I64 => BufferType::S64,
        Element::U8 => BufferType::U8,
        Element::U16 => BufferType::U16,
        Element::U32 => BufferType::U32,
        Element::F8E4M3Fn => BufferType::F8E4M3Fn,
        Element::Bf16 => BufferType::Bf16,
        Element::F16 => BufferType::F16,
        Element::F32 => BufferType::F32,
    }
}

/// A format's number, and the binding's name for it.
fn format_name(t: BufferType) -> (r: (u8, &'static str))
    ensures
        r.0 == number_of(t).0,
{
    proof {
        reveal(number_of);
    }
    match t {
        BufferType::Pred => (0, "Pred"),
        BufferType::S8 => (1, "S8"),
        BufferType::S32 => (2, "S32"),
        BufferType::S64 => (3, "S64"),
        BufferType::U8 => (4, "U8"),
        BufferType::U16 => (5, "U16"),
        BufferType::U32 => (6, "U32"),
        BufferType::F8E4M3Fn => (7, "F8E4M3Fn"),
        BufferType::Bf16 => (8, "Bf16"),
        BufferType::F16 => (9, "F16"),
        BufferType::F32 => (10, "F32"),
    }
}

/// The same array type.
fn same_type(a: &ArrayType, b: &ArrayType) -> (r: bool)
    ensures
        r ==> a.kind() == b.kind(),
{
    if format_name(buffer_type(a.element)).0 != format_name(buffer_type(b.element)).0
        || a.dims.len() != b.dims.len() {
        return false;
    }
    let mut i = 0;
    while i < a.dims.len()
        invariant
            i <= a.dims@.len() == b.dims@.len(),
            forall|j: int| 0 <= j < i ==> a.dims@[j] == b.dims@[j],
        decreases a.dims@.len() - i,
    {
        if a.dims[i] != b.dims[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a.dims@ =~= b.dims@);
        assert(format_of(a.element) == format_of(b.element));
    }
    true
}

/// A copy of an array type.
pub(super) fn copied(of: &ArrayType) -> (r: ArrayType)
    ensures
        r.kind() == of.kind(),
{
    let r = ArrayType { element: of.element, dims: of.dims.clone() };
    assert(r.dims@ =~= of.dims@);
    r
}

/// A copy of a signature.
pub(super) fn signature_copied(s: &ProgramSignature) -> (r: ProgramSignature)
    ensures
        r.kinds() == s.kinds(),
{
    let mut inputs: Vec<ProgramParameter> = Vec::with_capacity(s.inputs.len());
    for p in it: &s.inputs
        invariant
            inputs@.len() == it.index@,
            forall|i: int|
                0 <= i < inputs@.len() ==> (#[trigger] inputs@[i]).of.kind()
                    == s.inputs@[i].of.kind(),
    {
        inputs.push(ProgramParameter { of: copied(&p.of), donated: p.donated });
    }
    let mut outputs: Vec<ArrayType> = Vec::with_capacity(s.outputs.len());
    for a in it: &s.outputs
        invariant
            outputs@.len() == it.index@,
            forall|i: int|
                0 <= i < outputs@.len() ==> (#[trigger] outputs@[i]).kind() == s.outputs@[i].kind(),
    {
        outputs.push(copied(a));
    }
    let r = ProgramSignature { inputs, outputs };
    assert(r.kinds().inputs =~= s.kinds().inputs);
    assert(r.kinds().outputs =~= s.kinds().outputs);
    r
}

/// The lists are the same.
pub(super) fn same_places(a: &[usize], b: &[usize]) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// Whether the library's `gives` is `of`.
fn is_type(gives: &OutputType, of: &ArrayType) -> (r: bool)
    ensures
        r ==> array_of(gives.element, gives.dims@) == of.kind(),
{
    if format_name(gives.element).0 != format_name(buffer_type(of.element)).0 || gives.dims.len()
        != of.dims.len() {
        return false;
    }
    let mut i = 0;
    while i < of.dims.len()
        invariant
            i <= gives.dims@.len() == of.dims@.len(),
            forall|j: int| 0 <= j < i ==> 0 <= #[trigger] gives.dims@[j],
            forall|j: int| 0 <= j < i ==> #[trigger] gives.dims@[j] == of.dims@[j],
        decreases of.dims@.len() - i,
    {
        let have = gives.dims[i];
        if have < 0 {
            return false;
        }
        assert(have as u64 as int == have as int);
        if have as u64 != of.dims[i] {
            return false;
        }
        assert(gives.dims@[i as int] == of.dims@[i as int]);
        i += 1;
    }
    proof {
        reveal(number_of);
        assert(array_of(gives.element, gives.dims@).dims =~= of.kind().dims);
        assert(number_of(gives.element) == format_of(of.element));
    }
    true
}

/// An array's lengths, as the library takes them. `None`: one is too large for that.
pub(super) fn signed_lengths(of: &ArrayType) -> (r: Option<Vec<i64>>)
    ensures
        r matches Some(dims) ==> dims@.len() == of.dims@.len() && forall|i: int|
            0 <= i < dims@.len() ==> 0 <= #[trigger] dims@[i] && dims@[i] as nat
                == of.dims@[i] as nat,
{
    let mut dims: Vec<i64> = Vec::with_capacity(of.dims.len());
    let mut at = 0;
    while at < of.dims.len()
        invariant
            at == dims@.len() <= of.dims@.len(),
            forall|i: int|
                0 <= i < dims@.len() ==> 0 <= #[trigger] dims@[i] && dims@[i] as nat
                    == of.dims@[i] as nat,
        decreases of.dims@.len() - at,
    {
        if of.dims[at] > i64::MAX as u64 {
            return None;
        }
        dims.push(of.dims[at] as i64);
        at += 1;
    }
    Some(dims)
}

/// **Why a program is not the one of `signature` on `chips`**, if it is not: `runs_on` and `gives`
/// are the library's own word, `takes` is what the compiler's form says.
pub(super) fn program_wrong(
    signature: &ProgramSignature,
    chips: &[usize],
    runs_on: &[usize],
    takes: &[ProgramParameter],
    gives: &[OutputType],
) -> (r: Option<ProgramWrong>)
    ensures
        r is None ==> runs_on@ == chips@ && gives@.map_values(
            |t: OutputType| array_of(t.element, t.dims@),
        ) == signature.kinds().outputs,
{
    if !same_places(runs_on, chips) {
        return Some(
            ProgramWrong::Places { runs_on: slice_to_vec(runs_on), chips: slice_to_vec(chips) },
        );
    }
    if takes.len() != signature.inputs.len() {
        return Some(
            ProgramWrong::InputCount { counted: takes.len(), named: signature.inputs.len() },
        );
    }
    let mut at = 0;
    while at < takes.len()
        invariant
            takes@.len() == signature.inputs@.len(),
        decreases takes@.len() - at,
    {
        let (have, want) = (&takes[at], &signature.inputs[at]);
        if !same_type(&have.of, &want.of) {
            return Some(ProgramWrong::Input { at, is: copied(&have.of), says: copied(&want.of) });
        }
        if have.donated != want.donated {
            return Some(ProgramWrong::Donation { at, donated: have.donated });
        }
        at += 1;
    }
    if gives.len() != signature.outputs.len() {
        return Some(
            ProgramWrong::OutputCount { counted: gives.len(), named: signature.outputs.len() },
        );
    }
    let mut at = 0;
    while at < gives.len()
        invariant
            at <= gives@.len() == signature.outputs@.len(),
            forall|j: int|
                0 <= j < at ==> array_of((#[trigger] gives@[j]).element, gives@[j].dims@)
                    == signature.outputs@[j].kind(),
        decreases gives@.len() - at,
    {
        if !is_type(&gives[at], &signature.outputs[at]) {
            let element = format_name(gives[at].element).1;
            return Some(
                ProgramWrong::Output {
                    at,
                    element,
                    dims: gives[at].dims.clone(),
                    says: copied(&signature.outputs[at]),
                },
            );
        }
        at += 1;
    }
    assert(gives@.map_values(|t: OutputType| array_of(t.element, t.dims@))
        =~= signature.kinds().outputs);
    None
}

/// Why the rows of a program's devices are not its replicas in their order, if they are not.
/// Arguments and results go by the rows, and the program's own text by the replicas.
pub(super) fn replica_wrong(ids: &[LogicalId], devices: usize) -> (r: Option<ProgramWrong>)
    requires
        devices <= i32::MAX,
    ensures
        r is None ==> rows_are_replicas(ids@, devices as int),
{
    let mut row = 0;
    while row < devices
        invariant
            row <= devices <= i32::MAX,
            row <= ids@.len(),
            forall|c: int|
                0 <= c < row ==> (#[trigger] ids@[c]).replica == c && ids@[c].partition == 0,
        decreases devices - row,
    {
        if row >= ids.len() {
            return Some(ProgramWrong::Replica { row, replica: -1, partition: -1 });
        }
        let id = ids[row];
        let (replica, partition) = (id.replica, id.partition);
        if replica != row as i32 || partition != 0 {
            return Some(ProgramWrong::Replica { row, replica, partition });
        }
        row += 1;
    }
    if ids.len() != devices {
        let id = ids[devices];
        return Some(
            ProgramWrong::Replica { row: devices, replica: id.replica, partition: id.partition },
        );
    }
    proof {
        reveal(rows_are_replicas);
    }
    None
}

/// The first byte that is no truth value, if there is one.
pub(super) fn untruth(bytes: &[u8]) -> (r: Option<usize>)
    ensures
        r is None ==> forall|i: int| 0 <= i < bytes@.len() ==> #[trigger] bytes@[i] <= 1,
{
    let mut at = 0;
    while at < bytes.len()
        invariant
            at <= bytes@.len(),
            forall|i: int| 0 <= i < at ==> #[trigger] bytes@[i] <= 1,
        decreases bytes@.len() - at,
    {
        if bytes[at] > 1 {
            return Some(at);
        }
        at += 1;
    }
    None
}

// ---------------------------------------------------------------- An execution's arguments
/// An argument's array.
pub(super) open(super) spec fn array_in<A>(a: ProgramArgument<A>) -> A {
    match a {
        ProgramArgument::Donated(x) => x,
        ProgramArgument::Borrowed(x) => *x,
    }
}

/// The arguments of chip number `chip`, which is at `place`, are the program's.
#[verifier::opaque]
pub(super) open(super) spec fn own_right<L: PluginCalls>(
    own: Seq<ProgramArgument<TpuArray<L>>>,
    client: int,
    chip: int,
    place: int,
    kinds: Seq<ArrayKind>,
) -> bool {
    &&& own.len() == kinds.len()
    &&& forall|i: int|
        0 <= i < own.len() ==> {
            let a = array_in(#[trigger] own[i]);
            a.client == client && a.chip == chip && a.place == place && a.of.kind() == kinds[i]
                && a.as_made()
        }
}

/// The arguments of every chip are the program's.
#[verifier::opaque]
pub(super) open(super) spec fn all_right<L: PluginCalls>(
    inputs: Seq<ChipArguments<TpuArray<L>>>,
    client: int,
    chips: Seq<usize>,
    kinds: Seq<ArrayKind>,
) -> bool {
    &&& inputs.len() == chips.len()
    &&& forall|c: int|
        0 <= c < inputs.len() ==> own_right(
            (#[trigger] inputs[c]).arguments@,
            client as int,
            c,
            chips[c] as int,
            kinds,
        )
}

/// An argument's array, and whether it is donated.
pub(super) fn array_of_argument<'a, A>(argument: &'a ProgramArgument<'_, A>) -> (r: (&'a A, bool))
    ensures
        *r.0 == array_in(*argument),
{
    match argument {
        ProgramArgument::Donated(array) => (array, true),
        ProgramArgument::Borrowed(array) => (array, false),
    }
}

/// Why the arguments of one chip are not the program's, if they are not.
fn own_wrong<L: PluginCalls>(
    signature: &ProgramSignature,
    client: u64,
    chip: usize,
    place: usize,
    own: &[ProgramArgument<'_, TpuArray<L>>],
) -> (r: Option<ArgumentWrong>)
    ensures
        r is None ==> own_right(
            own@,
            client as int,
            chip as int,
            place as int,
            signature.kinds().inputs,
        ),
{
    if own.len() != signature.inputs.len() {
        return Some(ArgumentWrong::Count { chip, given: own.len(), named: signature.inputs.len() });
    }
    let mut at = 0;
    while at < own.len()
        invariant
            at <= own@.len() == signature.inputs@.len(),
            forall|i: int|
                0 <= i < at ==> {
                    let a = array_in(#[trigger] own@[i]);
                    a.client == client && a.chip == chip && a.place == place && a.of.kind()
                        == signature.inputs@[i].of.kind() && a.as_made()
                },
        decreases own@.len() - at,
    {
        let (array, donated) = array_of_argument(&own[at]);
        let takes = &signature.inputs[at];
        proof {
            use_type_invariant(array);
        }
        if donated != takes.donated {
            return Some(ArgumentWrong::Donation { chip, at, donated });
        }
        if array.chip != chip {
            return Some(ArgumentWrong::Elsewhere { chip, at, lies_on: array.chip });
        }
        if array.client != client || array.place != place {
            return Some(ArgumentWrong::OtherDevice { chip, at });
        }
        if !same_type(&array.of, &takes.of) {
            return Some(
                ArgumentWrong::Type { chip, at, is: copied(&array.of), takes: copied(&takes.of) },
            );
        }
        at += 1;
    }
    proof {
        reveal(own_right);
    }
    None
}

/// **Why `given` are not the arguments of a program of `signature` on `chips`**, if they are not.
/// The driver asks it before it hands anything to the library.
pub(super) fn arguments_wrong<L: PluginCalls>(
    signature: &ProgramSignature,
    client: u64,
    chips: &[usize],
    given: &[ChipArguments<'_, TpuArray<L>>],
) -> (r: Option<ArgumentWrong>)
    ensures
        r is None ==> all_right(given@, client as int, chips@, signature.kinds().inputs),
{
    if given.len() != chips.len() {
        return Some(ArgumentWrong::Chips { given: given.len(), chips: chips.len() });
    }
    let mut chip = 0;
    while chip < given.len()
        invariant
            chip <= given@.len() == chips@.len(),
            forall|c: int|
                0 <= c < chip ==> own_right(
                    (#[trigger] given@[c]).arguments@,
                    client as int,
                    c,
                    chips@[c] as int,
                    signature.kinds().inputs,
                ),
        decreases given@.len() - chip,
    {
        if let Some(wrong) = own_wrong(
            signature,
            client,
            chip,
            chips[chip],
            &given[chip].arguments,
        ) {
            return Some(wrong);
        }
        chip += 1;
    }
    proof {
        reveal(all_right);
    }
    None
}

/// The buffers of one chip's arguments.
fn own_buffers<'a, L: PluginCalls>(own: &'a [ProgramArgument<'_, TpuArray<L>>]) -> (r: Vec<
    &'a L::Buffer,
>)
    ensures
        r@.len() == own@.len(),
        forall|i: int| 0 <= i < r@.len() ==> *(#[trigger] r@[i]) == array_in(own@[i]).buffer,
{
    let mut out: Vec<&'a L::Buffer> = Vec::with_capacity(own.len());
    let mut at = 0;
    while at < own.len()
        invariant
            at == out@.len() <= own@.len(),
            forall|i: int|
                0 <= i < out@.len() ==> *(#[trigger] out@[i]) == array_in(own@[i]).buffer,
        decreases own@.len() - at,
    {
        out.push(&array_of_argument(&own[at]).0.buffer);
        at += 1;
    }
    out
}

/// **The buffers that the library gets are the arrays that the driver was given**, each on its
/// device.
pub(super) fn buffers_of<'a, L: PluginCalls>(
    inputs: &'a [ChipArguments<'_, TpuArray<L>>],
    client: Ghost<int>,
    chips: &[usize],
    kinds: Ghost<Seq<ArrayKind>>,
) -> (r: Vec<OnDevice<&'a L::Buffer>>)
    requires
        all_right(inputs@, client@, chips@, kinds@),
    ensures
        lent(r@) == given(inputs@),
        of_kinds(given(inputs@), chips@.len() as int, kinds@),
        r@.len() == chips@.len(),
        forall|c: int, i: int|
            0 <= c < r@.len() && 0 <= i < r@[c].buffers@.len() ==> (
            #[trigger] r@[c].buffers@[i]).holds().chip == chips@[c] && L::client_of(
                r@[c].buffers@[i],
            ) == client@,
{
    let mut out: Vec<OnDevice<&'a L::Buffer>> = Vec::with_capacity(inputs.len());
    let mut chip = 0;
    while chip < inputs.len()
        invariant
            chip == out@.len() <= inputs@.len(),
            forall|c: int|
                0 <= c < out@.len() ==> (#[trigger] out@[c]).buffers@.len()
                    == inputs@[c].arguments@.len(),
            forall|c: int, i: int|
                0 <= c < out@.len() && 0 <= i < out@[c].buffers@.len() ==> *(
                #[trigger] out@[c].buffers@[i]) == array_in(inputs@[c].arguments@[i]).buffer,
        decreases inputs@.len() - chip,
    {
        out.push(OnDevice { buffers: own_buffers(&inputs[chip].arguments) });
        chip += 1;
    }
    proof {
        reveal(all_right);
        reveal(own_right);
        reveal(of_kinds);
        let (l, g) = (lent(out@), given(inputs@));
        assert forall|c: int| 0 <= c < out@.len() implies #[trigger] l[c] == g[c] by {
            let own = inputs@[c].arguments@;
            assert(own_right(own, client@, c, chips@[c] as int, kinds@));
            assert forall|i: int| 0 <= i < own.len() implies #[trigger] l[c].arrays[i]
                == g[c].arrays[i] by {
                assert(array_in(own[i]).as_made());
                assert(*out@[c].buffers@[i] == array_in(own[i]).buffer);
            }
            assert(l[c].arrays =~= g[c].arrays);
        }
        assert(l =~= g);
        assert forall|c: int| 0 <= c < g.len() implies (#[trigger] g[c]).arrays.len()
            == kinds@.len() && forall|i: int|
            0 <= i < kinds@.len() ==> (#[trigger] g[c].arrays[i]).chip == c && g[c].arrays[i].kind
                == kinds@[i] && g[c].arrays[i].bytes.len() == size_of(kinds@[i]) by {
            let own = inputs@[c].arguments@;
            assert(own_right(own, client@, c, chips@[c] as int, kinds@));
            assert forall|i: int| 0 <= i < kinds@.len() implies (#[trigger] g[c].arrays[i]).chip
                == c && g[c].arrays[i].kind == kinds@[i] && g[c].arrays[i].bytes.len() == size_of(
                kinds@[i],
            ) by {
                assert(array_in(own[i]).as_made());
            }
        }
        assert forall|c: int, i: int|
            0 <= c < out@.len() && 0 <= i < out@[c].buffers@.len() implies (
        #[trigger] out@[c].buffers@[i]).holds().chip == chips@[c] && L::client_of(
            out@[c].buffers@[i],
        ) == client@ by {
            let own = inputs@[c].arguments@;
            assert(own_right(own, client@, c, chips@[c] as int, kinds@));
            assert(array_in(own[i]).as_made());
        }
    }
    out
}

// ---------------------------------------------------------------- What goes from hand to hand
/// The donated arrays of one chip, in the order of its arguments.
pub(super) fn donated_in<A>(own: Vec<ProgramArgument<'_, A>>) -> (r: Vec<A>)
    ensures
        r@ == donated_of(own@),
{
    let mut out = Vec::new();
    for argument in it: own
        invariant
            out@ == donated_of(own@.take(it.index@)),
    {
        proof {
            let i = it.index@;
            assert(own@.take(i + 1).drop_last() =~= own@.take(i));
            assert(own@.take(i + 1).last() == own@[i]);
        }
        match argument {
            ProgramArgument::Donated(array) => out.push(array),
            ProgramArgument::Borrowed(_) => {},
        }
    }
    assert(own@.take(own@.len() as int) =~= own@);
    out
}

/// The donated arrays of every chip, for a refusal.
pub(super) fn given_back<A>(inputs: Vec<ChipArguments<'_, A>>) -> (r: Vec<ChipArrays<A>>)
    ensures
        came_back(inputs@, r@),
{
    let mut out: Vec<ChipArrays<A>> = Vec::with_capacity(inputs.len());
    for own in it: inputs
        invariant
            out@.len() == it.index@,
            forall|c: int|
                0 <= c < out@.len() ==> (#[trigger] out@[c]).arrays@ == donated_of(
                    inputs@[c].arguments@,
                ),
    {
        out.push(ChipArrays { arrays: donated_in(own.arguments) });
    }
    proof {
        reveal(came_back);
    }
    out
}

/// The results of one chip, as arrays of it.
fn own_results<L: PluginCalls>(
    buffers: Vec<L::Buffer>,
    client: u64,
    chip: usize,
    place: usize,
    gives: &[ArrayType],
) -> (r: Vec<TpuArray<L>>)
    requires
        buffers@.len() == gives@.len(),
        forall|i: int|
            0 <= i < buffers@.len() ==> {
                let b = (#[trigger] buffers@[i]).holds();
                L::client_of(&buffers@[i]) == client && b.chip == place && b.kind
                    == gives@[i].kind() && b.bytes.len() == size_of(b.kind)
            },
    ensures
        r@.len() == buffers@.len(),
        forall|i: int|
            0 <= i < r@.len() ==> (#[trigger] r@[i]).holds() == (ChipBytes {
                chip: chip as int,
                ..buffers@[i].holds()
            }),
{
    let mut out: Vec<TpuArray<L>> = Vec::with_capacity(gives.len());
    for buffer in it: buffers
        invariant
            out@.len() == it.index@,
            buffers@.len() == gives@.len(),
            forall|i: int|
                0 <= i < buffers@.len() ==> {
                    let b = (#[trigger] buffers@[i]).holds();
                    L::client_of(&buffers@[i]) == client && b.chip == place && b.kind
                        == gives@[i].kind() && b.bytes.len() == size_of(b.kind)
                },
            forall|i: int|
                0 <= i < out@.len() ==> (#[trigger] out@[i]).holds() == (ChipBytes {
                    chip: chip as int,
                    ..buffers@[i].holds()
                }),
    {
        let of = copied(&gives[out.len()]);
        out.push(TpuArray { buffer, client, chip, place, of });
    }
    out
}

/// **The results that the driver gives are the library's, each on its own chip.**
pub(super) fn results_of<L: PluginCalls>(
    outputs: Vec<OnDevice<L::Buffer>>,
    client: u64,
    chips: &[usize],
    gives: &[ArrayType],
    kinds: Ghost<Seq<ArrayKind>>,
) -> (r: Vec<ChipArrays<TpuArray<L>>>)
    requires
        kinds@ == gives@.map_values(|a: ArrayType| a.kind()),
        outputs@.len() == chips@.len(),
        forall|c: int|
            0 <= c < outputs@.len() ==> (#[trigger] outputs@[c]).buffers@.len() == gives@.len(),
        results_are(outputs@, chips@.map_values(|n: usize| n as int), kinds@),
        forall|c: int, i: int|
            0 <= c < outputs@.len() && 0 <= i < outputs@[c].buffers@.len() ==> L::client_of(
                #[trigger] &outputs@[c].buffers@[i],
            ) == client,
    ensures
        gave(r@) == chips_hold(outputs@),
        of_kinds(gave(r@), chips@.len() as int, kinds@),
{
    let mut out: Vec<ChipArrays<TpuArray<L>>> = Vec::with_capacity(chips.len());
    proof {
        reveal(results_are);
    }
    for own in it: outputs
        invariant
            out@.len() == it.index@,
            outputs@.len() == chips@.len(),
            kinds@ == gives@.map_values(|a: ArrayType| a.kind()),
            forall|c: int|
                0 <= c < outputs@.len() ==> (#[trigger] outputs@[c]).buffers@.len() == gives@.len(),
            forall|c: int, i: int|
                0 <= c < outputs@.len() && 0 <= i < gives@.len() ==> {
                    let b = (#[trigger] outputs@[c].buffers@[i]).holds();
                    L::client_of(&outputs@[c].buffers@[i]) == client && b.chip == chips@[c]
                        && b.kind == kinds@[i] && b.bytes.len() == size_of(kinds@[i])
                },
            forall|c: int|
                0 <= c < out@.len() ==> (#[trigger] out@[c]).arrays@.len()
                    == outputs@[c].buffers@.len(),
            forall|c: int, i: int|
                0 <= c < out@.len() && 0 <= i < out@[c].arrays@.len() ==> (
                #[trigger] out@[c].arrays@[i]).holds() == (ChipBytes {
                    chip: c,
                    ..outputs@[c].buffers@[i].holds()
                }),
    {
        let chip = out.len();
        proof {
            assert(own == outputs@[chip as int]);
            assert forall|i: int| 0 <= i < own.buffers@.len() implies {
                let b = (#[trigger] own.buffers@[i]).holds();
                L::client_of(&own.buffers@[i]) == client && b.chip == chips@[chip as int] && b.kind
                    == gives@[i].kind() && b.bytes.len() == size_of(b.kind)
            } by {
                assert(outputs@[chip as int].buffers@[i] == own.buffers@[i]);
            }
        }
        out.push(
            ChipArrays { arrays: own_results::<L>(own.buffers, client, chip, chips[chip], gives) },
        );
    }
    proof {
        reveal(of_kinds);
        let (g, h) = (gave(out@), chips_hold(outputs@));
        assert forall|c: int| 0 <= c < out@.len() implies #[trigger] g[c] == h[c] by {
            assert forall|i: int| 0 <= i < out@[c].arrays@.len() implies #[trigger] g[c].arrays[i]
                == h[c].arrays[i] by {
                assert(out@[c].arrays@[i].holds() == (ChipBytes {
                    chip: c,
                    ..outputs@[c].buffers@[i].holds()
                }));
            }
            assert(g[c].arrays =~= h[c].arrays);
        }
        assert(g =~= h);
        assert forall|c: int| 0 <= c < g.len() implies (#[trigger] g[c]).arrays.len()
            == kinds@.len() && forall|i: int|
            0 <= i < kinds@.len() ==> (#[trigger] g[c].arrays[i]).chip == c && g[c].arrays[i].kind
                == kinds@[i] && g[c].arrays[i].bytes.len() == size_of(kinds@[i]) by {
            assert forall|i: int| 0 <= i < kinds@.len() implies (#[trigger] g[c].arrays[i]).chip
                == c && g[c].arrays[i].kind == kinds@[i] && g[c].arrays[i].bytes.len() == size_of(
                kinds@[i],
            ) by {
                let b = outputs@[c].buffers@[i].holds();
                assert(out@[c].arrays@[i].holds() == (ChipBytes { chip: c, ..b }));
            }
        }
    }
    out
}

} // verus!
