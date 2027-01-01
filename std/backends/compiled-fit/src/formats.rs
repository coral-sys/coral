//! **An array has the number format that the contract gives its numbers** (`check_formats`). Two
//! formats may be as wide as each other, and no other check of the start would see one taken for
//! the other: the bytes are the right ones and the words come out wrong.
//!
//! It is said by bytes: an array that has a byte of a number has that number's format. So no array
//! can be overlooked, and none has to be named.
#[cfg(verus_keep_ghost)]
use crate::apart::*;
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::data::*;
use crate::misfit::ProgramMisfit;
use crate::pieces::*;
#[cfg(verus_keep_ghost)]
use crate::places::*;
use crate::reads::view_once;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::format_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::fits::port_bytes;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::box_ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::paged::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::*;
use coral_plan_ir::data::*;
use coral_plan_schema::program::{ElementWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::received;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// **An array of elements `e` may have cell `k` of the numbers of the plan's format `id`.** A
/// number of 16 or 32 bits may be said to be a whole number of the same width, since programs pass
/// floats on in that form. A name that does not stand here allows nothing.
///
/// A number of `coral/fp8-e4m3-blk` has two cells: its code, and then the scale of its block, an
/// f32. **Each may lie in an array of its own type alone, so neither passes for the other.** Of a
/// scale this says that its array has f32 numbers, and no more: which block it belongs to is said
/// by the view's places. That the program multiplies each code by the scale of its own block is
/// believed of the text, and no check of the start sees two blocks' scales exchanged inside a
/// program.
///
/// A number of every other format has one cell, and `k` says nothing of it. Codes that are stored
/// by themselves (`coral/fp8-e4m3`) and scales that are powers of two in a byte (`coral/ue8m0`) are
/// kept and handed on as whole numbers, often in one array. **So the start does not tell a code
/// from such a scale:** only the contract's places say which byte is which.
///
/// A byte that is a number only between two bounds (`coral/u8-within`) is a whole number too.
/// **That each byte of the array keeps to the bounds is not said here,** and this check does not
/// look. The load of the weights does, before a device opens: `check_tensor`
/// (`runtime/runner/src/loader/model_weights.rs`) refuses a source with a byte that is no number,
/// and `weights_checked` (`runtime/serving/src/opened.rs`) is what an open session has of it. The
/// bounds are those that the model names for that source: one that it names as plain bytes
/// (`coral/u8`) may hold any.
// verus-lint: allow(no-new-open-spec): the names are a part of the statement, which a reader has to see
pub open spec fn allows(id: Seq<char>, k: int, e: ElementWire) -> bool {
    ||| id == "coral/bf16"@ && (e is Bf16 || e is U16)
    ||| id == "coral/f32"@ && (e is F32 || e is U32)
    ||| id == "coral/i32"@ && e is I32
    ||| id == "coral/u32"@ && e is U32
    ||| id == "coral/i64"@ && e is I64
    ||| (id == "coral/u8"@ || id == "coral/u8-within"@) && e is U8
    ||| id == "coral/i64-within"@ && e is I64
    ||| id == "coral/ue8m0"@ && e is U8
    ||| id == "coral/fp8-e4m3"@ && e is U8
    ||| id == "coral/fp8-e4m3-blk"@ && (k == 0 && e is F8E4M3Fn || k == 1 && e is F32)
}

/// The elements of an array that has words of the kind `k`. No array has unsigned words of 8 bytes.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn has_words(k: WordKindData, e: ElementWire) -> bool {
    match k {
        WordKindData::U8 => e is U8,
        WordKindData::U32 => e is U32,
        WordKindData::I32 => e is I32,
        WordKindData::I64 => e is I64,
        WordKindData::U64 => false,
    }
}

/// **A whole number of 8 bytes may lie in an array as two I32**, if its format says that it is
/// neither below 0 nor as great as 2^31: `coral/i64-within` with such a greatest number, whose cell
/// is the 8 bytes. An entry of a table of numbers can be taken so by a program that reads 32-bit
/// numbers alone. Plain `coral/i64` has no bound and may not.
///
/// This says which array may have the bytes, and no more. Which of the two I32 is the lower half,
/// and that the array's last length is twice that of the numbers, no check of the start sees: it is
/// the program's own meaning.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn in_pairs(s: RegisteredSpec, width: u64, e: ElementWire) -> bool {
    &&& s.id@ == "coral/i64-within"@ && width == 8 && e is I32
    &&& s.attributes@.len() == 2 && s.attributes@[1] < 0x8000_0000
}

/// The plan's format `codec` is on its list, and an array of elements `e` may have cell `k` of its
/// numbers, which is `width` bytes wide.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn format_allows(
    d: DeploymentData,
    codec: u64,
    k: int,
    width: u64,
    e: ElementWire,
) -> bool {
    &&& codec < d.policy.codecs@.len() && (allows(d.policy.codecs@[codec as int].id@, k, e)
        || in_pairs(d.policy.codecs@[codec as int], width, e))
    &&& width as int % format_of(e).1 as int == 0
}

/// The bytes of argument `i` where the launch lays it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn argument_bytes(w: ProgramWire, l: LaunchData, on: (Args, Mem), i: int) -> ISet<
    Addr,
> {
    port_bytes(
        port_of(w.takes@[i].slot as int, w.takes@[i].array, w.mesh as int),
        received(l.den(), on.0, on.1),
    )
}

/// The bytes of result `r`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn result_bytes(w: ProgramWire, l: LaunchData, on: (Args, Mem), r: int) -> ISet<
    Addr,
> {
    port_bytes(
        port_of(slot_of_result(w, r), w.gives@[r].array, w.mesh as int),
        received(l.den(), on.0, on.1),
    )
}

/// An argument that has a byte of a number that a port reads has a format that the port's allows.
#[verifier::opaque]
pub open spec fn ports_formatted(
    d: DeploymentData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    on: (Args, Mem),
) -> bool {
    forall|p: int, k: int, pt: Point, i: int, x: Addr|
        #![trigger cell_bytes(on.1, on.0, pt, c.inputs@[p].view.cells@[k].den()).contains(x), argument_bytes(w, l, on, i).contains(x)]
        0 <= p < c.inputs@.len() && 0 <= k < c.inputs@[p].view.cells@.len() && point_ok(
            on.1,
            on.0,
            c.inputs@[p].view.den(),
            pt,
        ) && 0 <= i < w.takes@.len() && cell_bytes(
            on.1,
            on.0,
            pt,
            c.inputs@[p].view.cells@[k].den(),
        ).contains(x) && argument_bytes(w, l, on, i).contains(x) ==> format_allows(
            d,
            c.inputs@[p].view.codec,
            k,
            c.inputs@[p].view.cells@[k].width,
            w.takes@[i].array.element,
        )
}

/// A result that has a byte of a number that an output stores has a format that the output's
/// allows.
///
/// Unit `k` of a store is held as cell `k` of its numbers. **That it is that cell is taken from the
/// contracts' builders and not asked here:** they give every store one unit, its first cell.
#[verifier::opaque]
pub open spec fn outputs_formatted(
    d: DeploymentData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    on: (Args, Mem),
) -> bool {
    forall|o: int, k: int, pt: Point, r: int, x: Addr|
        #![trigger cell_bytes(on.1, on.0, pt, c.outputs@[o].view.write_units@[k].den()).contains(x), result_bytes(w, l, on, r).contains(x)]
        0 <= o < c.outputs@.len() && 0 <= k < c.outputs@[o].view.write_units@.len() && point_ok(
            on.1,
            on.0,
            c.outputs@[o].view.den(),
            pt,
        ) && 0 <= r < w.gives@.len() && cell_bytes(
            on.1,
            on.0,
            pt,
            c.outputs@[o].view.write_units@[k].den(),
        ).contains(x) && result_bytes(w, l, on, r).contains(x) ==> format_allows(
            d,
            c.outputs@[o].view.codec,
            k,
            c.outputs@[o].view.write_units@[k].width,
            w.gives@[r].array.element,
        )
}

/// An argument that has a byte of a word of term `a`, at a point of the box `bs`, has just the
/// word's kind.
#[verifier::opaque]
pub open spec fn term_formatted(
    w: ProgramWire,
    l: LaunchData,
    a: AffineData,
    bs: Seq<Linear>,
    on: (Args, Mem),
) -> bool {
    forall|j: int, pt: Point, i: int, x: Addr|
        #![trigger word_bytes(on.0, pt, a.words@[j].1.den()).contains(x), argument_bytes(w, l, on, i).contains(x)]
        0 <= j < a.words@.len() && at_box(on.0, pt, bs) && 0 <= i < w.takes@.len() && word_bytes(
            on.0,
            pt,
            a.words@[j].1.den(),
        ).contains(x) && argument_bytes(w, l, on, i).contains(x) ==> has_words(
            a.words@[j].1.kind,
            w.takes@[i].array.element,
        )
}

/// The same of every word that view `v` reads: those that say where its numbers are, and those of
/// its conditions.
#[verifier::opaque]
pub open spec fn words_formatted(
    w: ProgramWire,
    l: LaunchData,
    v: ViewData,
    on: (Args, Mem),
) -> bool {
    let bs = linears_den(v.bounds@);
    &&& forall|k: int|
        0 <= k < v.cells@.len() ==> term_formatted(w, l, (#[trigger] v.cells@[k]).offset, bs, on)
    &&& forall|k: int|
        0 <= k < v.write_units@.len() ==> term_formatted(
            w,
            l,
            (#[trigger] v.write_units@[k]).offset,
            bs,
            on,
        )
    &&& forall|k: int|
        0 <= k < v.guards@.len() ==> term_formatted(w, l, #[trigger] v.guards@[k], bs, on)
}

/// **Every array of program `w` has the number format that contract `c` gives the numbers in it**,
/// whatever the plan's numbers and the memory are, if the event's facts about whole numbers hold:
/// those that ports read and outputs store, and the words of tables.
#[verifier::opaque]
pub open spec fn formats_right(d: DeploymentData, q: int, c: ContractData, w: ProgramWire) -> bool {
    let e = c.events@[0];
    let l = e.launches@[0];
    forall|args: Args, m: Mem| #[trigger]
        args_ok(d.den(), q as nat, args) && #[trigger] ints_hold(asserts_den(e.int_pre@), m, args)
            ==> {
            &&& ports_formatted(d, w, l, c, (args, m))
            &&& outputs_formatted(d, w, l, c, (args, m))
            &&& forall|v: int|
                0 <= v < e.reads@.len() ==> words_formatted(w, l, #[trigger] e.reads@[v], (args, m))
        }
}

// ---------------------------------------------------------------- A whole launch
/// `own` are the arguments of the launch, where it lays them.
#[verifier::opaque]
spec fn are_taken(f: FrameData, l: LaunchData, w: ProgramWire, own: Arrays) -> bool {
    &&& own.places@.len() == w.takes@.len() && own.elements@.len() == w.takes@.len()
    &&& forall|i: int|
        0 <= i < w.takes@.len() ==> laid_at(
            f,
            l,
            w.takes@[i].slot as int,
            w.takes@[i].array,
            #[trigger] own.places@[i],
        ) && own.elements@[i] == w.takes@[i].array.element
}

/// `own` are its results.
#[verifier::opaque]
spec fn are_given(f: FrameData, l: LaunchData, w: ProgramWire, own: Arrays) -> bool {
    &&& own.places@.len() == w.gives@.len() && own.elements@.len() == w.gives@.len()
    &&& forall|r: int|
        0 <= r < w.gives@.len() ==> laid_at(
            f,
            l,
            slot_of_result(w, r),
            w.gives@[r].array,
            #[trigger] own.places@[r],
        ) && own.elements@[r] == w.gives@[r].array.element
}

/// The arguments with their places and formats.
fn arrays_taken(f: &FrameData, l: &LaunchData, w: &ProgramWire, steps: &mut u64) -> (r: Option<
    Arrays,
>)
    ensures
        r matches Some(x) ==> x.right(*f) && are_taken(*f, *l, *w, x),
{
    let places = find_taken(f, l, w, steps)?;
    let mut elements: Vec<ElementWire> = Vec::new();
    while elements.len() < w.takes.len()
        invariant
            elements@.len() <= w.takes@.len(),
            forall|i: int|
                0 <= i < elements@.len() ==> #[trigger] elements@[i] == w.takes@[i].array.element,
        decreases w.takes@.len() - elements@.len(),
    {
        elements.push(w.takes[elements.len()].array.element);
    }
    proof {
        reveal(are_taken);
    }
    Arrays::new(f, places, elements)
}

/// The results with their places and formats.
fn arrays_given(f: &FrameData, l: &LaunchData, w: &ProgramWire, steps: &mut u64) -> (r: Option<
    Arrays,
>)
    ensures
        r matches Some(x) ==> x.right(*f) && are_given(*f, *l, *w, x),
{
    let places = find_given(f, l, w, steps)?;
    let mut elements: Vec<ElementWire> = Vec::new();
    while elements.len() < w.gives.len()
        invariant
            elements@.len() <= w.gives@.len(),
            forall|i: int|
                0 <= i < elements@.len() ==> #[trigger] elements@[i] == w.gives@[i].array.element,
        decreases w.gives@.len() - elements@.len(),
    {
        elements.push(w.gives[elements.len()].array.element);
    }
    proof {
        reveal(are_given);
    }
    Arrays::new(f, places, elements)
}

/// The cells of every port, against the arguments.
#[verifier::opaque]
spec fn ports_checked(
    d: DeploymentData,
    at: (Deployment, nat, FrameData),
    own: Arrays,
    c: ContractData,
    pre: Seq<AssertData>,
) -> bool {
    forall|p: int, k: int|
        #![trigger c.inputs@[p].view.cells@[k]]
        0 <= p < c.inputs@.len() && 0 <= k < c.inputs@[p].view.cells@.len() ==> cell_formatted(
            d,
            at,
            own,
            c.inputs@[p].view.cells@[k],
            k,
            c.inputs@[p].view,
            pre,
        )
}

/// The write units of every output, against the results.
#[verifier::opaque]
spec fn outputs_checked(
    d: DeploymentData,
    at: (Deployment, nat, FrameData),
    own: Arrays,
    c: ContractData,
    pre: Seq<AssertData>,
) -> bool {
    forall|o: int, k: int|
        #![trigger c.outputs@[o].view.write_units@[k]]
        0 <= o < c.outputs@.len() && 0 <= k < c.outputs@[o].view.write_units@.len()
            ==> cell_formatted(
            d,
            at,
            own,
            c.outputs@[o].view.write_units@[k],
            k,
            c.outputs@[o].view,
            pre,
        )
}

/// `ports_checked`, soundly.
fn check_ports(
    d: &DeploymentData,
    f: &FrameData,
    at: Ghost<(Deployment, nat, FrameData)>,
    own: &Arrays,
    c: &ContractData,
    pre: &Vec<AssertData>,
) -> (ok: bool)
    requires
        own.right(*f) && at@.2 == *f,
    ensures
        ok ==> ports_checked(*d, at@, *own, *c, pre@),
{
    let mut steps: u64 = 0;
    let mut p: usize = 0;
    while p < c.inputs.len()
        invariant
            p <= c.inputs@.len(),
            own.right(*f) && at@.2 == *f,
            forall|j: int, k: int|
                #![trigger c.inputs@[j].view.cells@[k]]
                0 <= j < p && 0 <= k < c.inputs@[j].view.cells@.len() ==> cell_formatted(
                    *d,
                    at@,
                    *own,
                    c.inputs@[j].view.cells@[k],
                    k,
                    c.inputs@[j].view,
                    pre@,
                ),
        decreases c.inputs@.len() - p,
    {
        let v = &c.inputs[p].view;
        let x = match view_once(f, v, pre, &mut steps) {
            Some(x) => x,
            None => return false,
        };
        proof {
            reveal(view_fits_pre);
        }
        if !check_cells(d, f, at, own, &v.cells, &x) {
            return false;
        }
        p += 1;
    }
    proof {
        reveal(ports_checked);
    }
    true
}

/// `outputs_checked`, soundly.
fn check_outputs(
    d: &DeploymentData,
    f: &FrameData,
    at: Ghost<(Deployment, nat, FrameData)>,
    own: &Arrays,
    c: &ContractData,
    pre: &Vec<AssertData>,
) -> (ok: bool)
    requires
        own.right(*f) && at@.2 == *f,
    ensures
        ok ==> outputs_checked(*d, at@, *own, *c, pre@),
{
    let mut steps: u64 = 0;
    let mut o: usize = 0;
    while o < c.outputs.len()
        invariant
            o <= c.outputs@.len(),
            own.right(*f) && at@.2 == *f,
            forall|j: int, k: int|
                #![trigger c.outputs@[j].view.write_units@[k]]
                0 <= j < o && 0 <= k < c.outputs@[j].view.write_units@.len() ==> cell_formatted(
                    *d,
                    at@,
                    *own,
                    c.outputs@[j].view.write_units@[k],
                    k,
                    c.outputs@[j].view,
                    pre@,
                ),
        decreases c.outputs@.len() - o,
    {
        let v = &c.outputs[o].view;
        let x = match view_once(f, v, pre, &mut steps) {
            Some(x) => x,
            None => return false,
        };
        proof {
            reveal(view_fits_pre);
        }
        if !check_cells(d, f, at, own, &v.write_units, &x) {
            return false;
        }
        o += 1;
    }
    proof {
        reveal(outputs_checked);
    }
    true
}

/// `view_checked` of every read of the event.
fn check_reads(
    f: &FrameData,
    at: Ghost<(Deployment, nat, FrameData)>,
    own: &Arrays,
    e: &EventData,
) -> (ok: bool)
    requires
        own.right(*f) && at@.2 == *f,
    ensures
        ok ==> forall|v: int|
            0 <= v < e.reads@.len() ==> view_checked(at@, *own, #[trigger] e.reads@[v]),
{
    let mut steps: u64 = 0;
    let mut v: usize = 0;
    while v < e.reads.len()
        invariant
            v <= e.reads@.len(),
            own.right(*f) && at@.2 == *f,
            forall|j: int| 0 <= j < v ==> view_checked(at@, *own, #[trigger] e.reads@[j]),
        decreases e.reads@.len() - v,
    {
        let x = match view_once(f, &e.reads[v], &e.int_pre, &mut steps) {
            Some(x) => x,
            None => return false,
        };
        if !check_view_words(f, at, own, &x, &mut steps) {
            return false;
        }
        v += 1;
    }
    true
}

/// The words of a term, from the arrays' places to the statement.
proof fn lemma_term(
    at: (Deployment, nat, FrameData),
    of: (ProgramWire, LaunchData),
    own: Arrays,
    a: AffineData,
    bs: Seq<Linear>,
    on: (Args, Mem),
)
    requires
        admitted(at, on.0),
        ready(on.0, at.2),
        are_taken(at.2, of.1, of.0, own),
        words_checked(at, own, a, bs),
    ensures
        term_formatted(of.0, of.1, a, bs, on),
{
    reveal(term_formatted);
    reveal(words_checked);
    reveal(are_taken);
    let (w, l) = of;
    assert forall|j: int, pt: Point, i: int, x: Addr|
        #![trigger word_bytes(on.0, pt, a.words@[j].1.den()).contains(x), argument_bytes(w, l, on, i).contains(x)]
        0 <= j < a.words@.len() && at_box(on.0, pt, bs) && 0 <= i < w.takes@.len() && word_bytes(
            on.0,
            pt,
            a.words@[j].1.den(),
        ).contains(x) && argument_bytes(w, l, on, i).contains(x) implies has_words(
        a.words@[j].1.kind,
        w.takes@[i].array.element,
    ) by {
        assert(word_formatted(at, own, a.words@[j].1, bs));
        reveal(word_formatted);
        lemma_argument(at, of, own, on, i);
        assert(bytes_at(on.0, own.places@[i]).contains(x));
        assert(has_words(a.words@[j].1.kind, own.elements@[i]));
    }
}

/// An argument's bytes are those of its place.
proof fn lemma_argument(
    at: (Deployment, nat, FrameData),
    of: (ProgramWire, LaunchData),
    own: Arrays,
    on: (Args, Mem),
    i: int,
)
    requires
        ready(on.0, at.2),
        are_taken(at.2, of.1, of.0, own),
        0 <= i < of.0.takes@.len(),
    ensures
        argument_bytes(of.0, of.1, on, i) == bytes_at(on.0, own.places@[i]),
        own.places@.len() == of.0.takes@.len(),
        own.elements@[i] == of.0.takes@[i].array.element,
{
    reveal(are_taken);
    let (w, l) = of;
    lemma_port(
        at.2,
        l,
        w.takes@[i].slot as int,
        w.takes@[i].array,
        own.places@[i],
        w.mesh as int,
        on,
    );
}

/// A result's bytes are those of its place.
proof fn lemma_result(
    at: (Deployment, nat, FrameData),
    of: (ProgramWire, LaunchData),
    own: Arrays,
    on: (Args, Mem),
    r: int,
)
    requires
        ready(on.0, at.2),
        are_given(at.2, of.1, of.0, own),
        0 <= r < of.0.gives@.len(),
    ensures
        result_bytes(of.0, of.1, on, r) == bytes_at(on.0, own.places@[r]),
        own.places@.len() == of.0.gives@.len(),
        own.elements@[r] == of.0.gives@[r].array.element,
{
    reveal(are_given);
    let (w, l) = of;
    lemma_port(at.2, l, slot_of_result(w, r), w.gives@[r].array, own.places@[r], w.mesh as int, on);
}

/// What the checks have shown, in the words of `formats_right`.
proof fn lemma_formats(
    d: DeploymentData,
    q: int,
    c: ContractData,
    w: ProgramWire,
    taken: Arrays,
    given: Arrays,
)
    requires
        0 <= q < d.plans@.len(),
        c.events@.len() == 1 && c.events@[0].launches@.len() == 1,
        ({
            let (e, f) = (c.events@[0], d.plans@[q].frame);
            let at = (d.den(), q as nat, f);
            &&& are_taken(f, e.launches@[0], w, taken) && are_given(f, e.launches@[0], w, given)
            &&& ports_checked(d, at, taken, c, e.int_pre@)
            &&& outputs_checked(d, at, given, c, e.int_pre@)
            &&& forall|v: int|
                0 <= v < e.reads@.len() ==> view_checked(at, taken, #[trigger] e.reads@[v])
        }),
    ensures
        formats_right(d, q, c, w),
{
    reveal(formats_right);
    let (e, f) = (c.events@[0], d.plans@[q].frame);
    let (l, pre, at) = (e.launches@[0], e.int_pre@, (d.den(), q as nat, f));
    assert forall|args: Args, m: Mem| #[trigger]
        args_ok(d.den(), q as nat, args) && #[trigger] ints_hold(
            asserts_den(pre),
            m,
            args,
        ) implies {
        &&& ports_formatted(d, w, l, c, (args, m))
        &&& outputs_formatted(d, w, l, c, (args, m))
        &&& forall|v: int|
            0 <= v < e.reads@.len() ==> words_formatted(w, l, #[trigger] e.reads@[v], (args, m))
    } by {
        let on = (args, m);
        assert(d.den().plans[q].frame == f.den()) by {
            reveal(PlanData::den);
        }
        assert(admitted(at, args));
        lemma_frame_params(d.den(), q as nat, args, f);
        assert(ready(args, f)) by {
            reveal(ready);
        }
        lemma_ports(d, at, (w, l), taken, c, on);
        lemma_outputs(d, at, (w, l), given, c, on);
        assert forall|v: int| 0 <= v < e.reads@.len() implies words_formatted(
            w,
            l,
            #[trigger] e.reads@[v],
            on,
        ) by {
            lemma_view(at, (w, l), taken, e.reads@[v], on);
        }
    }
}

/// The words of a view, from the arrays' places to the statement.
proof fn lemma_view(
    at: (Deployment, nat, FrameData),
    of: (ProgramWire, LaunchData),
    own: Arrays,
    v: ViewData,
    on: (Args, Mem),
)
    requires
        admitted(at, on.0),
        ready(on.0, at.2),
        are_taken(at.2, of.1, of.0, own),
        view_checked(at, own, v),
    ensures
        words_formatted(of.0, of.1, v, on),
{
    reveal(words_formatted);
    let bs = linears_den(v.bounds@);
    assert forall|k: int| 0 <= k < v.cells@.len() implies term_formatted(
        of.0,
        of.1,
        (#[trigger] v.cells@[k]).offset,
        bs,
        on,
    ) by {
        lemma_term(at, of, own, v.cells@[k].offset, bs, on);
    }
    assert forall|k: int| 0 <= k < v.write_units@.len() implies term_formatted(
        of.0,
        of.1,
        (#[trigger] v.write_units@[k]).offset,
        bs,
        on,
    ) by {
        lemma_term(at, of, own, v.write_units@[k].offset, bs, on);
    }
    assert forall|k: int| 0 <= k < v.guards@.len() implies term_formatted(
        of.0,
        of.1,
        #[trigger] v.guards@[k],
        bs,
        on,
    ) by {
        lemma_term(at, of, own, v.guards@[k], bs, on);
    }
}

/// The numbers that ports read, from the arrays' places to the statement.
proof fn lemma_ports(
    d: DeploymentData,
    at: (Deployment, nat, FrameData),
    of: (ProgramWire, LaunchData),
    own: Arrays,
    c: ContractData,
    on: (Args, Mem),
)
    requires
        admitted(at, on.0),
        ready(on.0, at.2),
        ints_hold(asserts_den(c.events@[0].int_pre@), on.1, on.0),
        are_taken(at.2, of.1, of.0, own),
        ports_checked(d, at, own, c, c.events@[0].int_pre@),
    ensures
        ports_formatted(d, of.0, of.1, c, on),
{
    reveal(ports_formatted);
    reveal(ports_checked);
    let (w, l) = of;
    assert forall|p: int, k: int, pt: Point, i: int, x: Addr|
        #![trigger cell_bytes(on.1, on.0, pt, c.inputs@[p].view.cells@[k].den()).contains(x), argument_bytes(w, l, on, i).contains(x)]
        0 <= p < c.inputs@.len() && 0 <= k < c.inputs@[p].view.cells@.len() && point_ok(
            on.1,
            on.0,
            c.inputs@[p].view.den(),
            pt,
        ) && 0 <= i < w.takes@.len() && cell_bytes(
            on.1,
            on.0,
            pt,
            c.inputs@[p].view.cells@[k].den(),
        ).contains(x) && argument_bytes(w, l, on, i).contains(x) implies format_allows(
        d,
        c.inputs@[p].view.codec,
        k,
        c.inputs@[p].view.cells@[k].width,
        w.takes@[i].array.element,
    ) by {
        let (v, cell) = (c.inputs@[p].view, c.inputs@[p].view.cells@[k]);
        assert(cell_formatted(d, at, own, cell, k, v, c.events@[0].int_pre@));
        reveal(cell_formatted);
        lemma_argument(at, of, own, on, i);
        assert(bytes_at(on.0, own.places@[i]).contains(x));
        assert(format_allows(d, v.codec, k, cell.width, own.elements@[i]));
    }
}

/// The numbers that outputs store, from the arrays' places to the statement.
proof fn lemma_outputs(
    d: DeploymentData,
    at: (Deployment, nat, FrameData),
    of: (ProgramWire, LaunchData),
    own: Arrays,
    c: ContractData,
    on: (Args, Mem),
)
    requires
        admitted(at, on.0),
        ready(on.0, at.2),
        ints_hold(asserts_den(c.events@[0].int_pre@), on.1, on.0),
        are_given(at.2, of.1, of.0, own),
        outputs_checked(d, at, own, c, c.events@[0].int_pre@),
    ensures
        outputs_formatted(d, of.0, of.1, c, on),
{
    reveal(outputs_formatted);
    reveal(outputs_checked);
    let (w, l) = of;
    assert forall|o: int, k: int, pt: Point, r: int, x: Addr|
        #![trigger cell_bytes(on.1, on.0, pt, c.outputs@[o].view.write_units@[k].den()).contains(x), result_bytes(w, l, on, r).contains(x)]
        0 <= o < c.outputs@.len() && 0 <= k < c.outputs@[o].view.write_units@.len() && point_ok(
            on.1,
            on.0,
            c.outputs@[o].view.den(),
            pt,
        ) && 0 <= r < w.gives@.len() && cell_bytes(
            on.1,
            on.0,
            pt,
            c.outputs@[o].view.write_units@[k].den(),
        ).contains(x) && result_bytes(w, l, on, r).contains(x) implies format_allows(
        d,
        c.outputs@[o].view.codec,
        k,
        c.outputs@[o].view.write_units@[k].width,
        w.gives@[r].array.element,
    ) by {
        let (v, cell) = (c.outputs@[o].view, c.outputs@[o].view.write_units@[k]);
        assert(cell_formatted(d, at, own, cell, k, v, c.events@[0].int_pre@));
        reveal(cell_formatted);
        lemma_result(at, of, own, on, r);
        assert(bytes_at(on.0, own.places@[r]).contains(x));
        assert(format_allows(d, v.codec, k, cell.width, own.elements@[r]));
    }
}

/// Whether some array may have cell `k` of the numbers of the plan's format `id`. A plan with a
/// cell that none may have starts with no program; a test asks it of a model's contracts before
/// that.
pub fn check_cell_known(id: &str, k: usize) -> (r: bool)
    ensures
        r ==> exists|e: ElementWire| allows(id@, k as int, e),
{
    let all = [
        ElementWire::U8,
        ElementWire::U16,
        ElementWire::U32,
        ElementWire::I32,
        ElementWire::I64,
        ElementWire::F8E4M3Fn,
        ElementWire::F32,
    ];
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
        decreases all@.len() - i,
    {
        if is_allowed(id, k, all[i]) {
            assert(allows(id@, k as int, all@[i as int]));
            return true;
        }
        i += 1;
    }
    false
}

/// Whether every array of the program has the format of the numbers in it. A contract that is not
/// one launch of a plan that there is has no such program.
pub fn check_formats(d: &DeploymentData, q: usize, c: &ContractData, w: &ProgramWire) -> (r: Result<
    (),
    ProgramMisfit,
>)
    ensures
        r is Ok ==> formats_right(*d, q as int, *c, *w),
{
    if q >= d.plans.len() || c.events.len() != 1 || c.events[0].launches.len() != 1 {
        return Err(ProgramMisfit::NotOneLaunch);
    }
    let f = &d.plans[q].frame;
    let e = &c.events[0];
    let l = &e.launches[0];
    let at = Ghost((d.den(), q as nat, *f));
    let mut steps: u64 = 0;
    let Some(taken) = arrays_taken(f, l, w, &mut steps) else {
        return Err(ProgramMisfit::NoPlace);
    };
    let Some(given) = arrays_given(f, l, w, &mut steps) else {
        return Err(ProgramMisfit::NoPlace);
    };
    if !check_ports(d, f, at, &taken, c, &e.int_pre) || !check_outputs(
        d,
        f,
        at,
        &given,
        c,
        &e.int_pre,
    ) {
        return Err(ProgramMisfit::OtherFormat);
    }
    if !check_reads(f, at, &taken, e) {
        return Err(ProgramMisfit::OtherWords);
    }
    proof {
        lemma_formats(*d, q as int, *c, *w, taken, given);
    }
    Ok(())
}

} // verus!
