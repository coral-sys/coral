//! **A text is that of a module which meets its unit's contract**: the check of a finished module
//! ([`refusals`]) with a promise that names the module alone (`module_is_right`), and the way
//! from a plan's unit and the bytes of a pinned text to it ([`check_pinned`]).
//!
//! The check of a module takes for granted what the pinned kernels give that its notes name. A
//! text shows no note, so here each kernel that a note names has to be one that the module calls
//! (`calls_keep`): what is believed is then said of the text's own calls, and of no others.
//!
//! The bytes are held against those that `Module::text_and_runs` writes of the module, whose
//! promise is what the text says ([`crate::meaning::lines`], [`crate::meaning::text`]).
use super::{refusals, Unchecked, WhoHasWhat};
#[cfg(verus_keep_ghost)]
use super::{kernels_keep, reads_the_tables, rows_are_drawn};
#[cfg(verus_keep_ghost)]
use crate::checked::tables::f32_is_its_format;
use crate::builder::finished::NotedModule;
use crate::builder::{same_element, same_shape};
use crate::calls::believed::signed;
#[cfg(verus_keep_ghost)]
use crate::calls::believed::is_signed;
use crate::calls::{CallRole, PinnedCall, PinnedCalls};
use crate::checked::note::LoweringNote;
use crate::compose::formats::{has_code_row, has_f32_row, has_one_row_each};
#[cfg(verus_keep_ghost)]
use crate::compose::formats::{has_row_of, one_row_each};
use crate::ir::{Element, Module, Operation, Type};
use crate::layout::{BufferArrays, MeshShape};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::ByteReading, lines_say::clamps_read_once, unit::*, wire::read_contract, RunStart,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::decoded_by,
    attention::{is_attention, kernel_attends, PagedCall, PagedSizes},
    attention_stores::*,
    attention_windowed::{is_windowed, kernel_attends_windowed, WindowedCall},
    attention_windowed_stores::*,
    bytes::new_named_whole,
    experts::{
        tiled_call::{adds_up, is_tiled, kernel_adds_the_experts, may_add, TiledCall},
        tiled_fillings::lemma_adds_known,
    },
    attention_fillings::*,
    attention_windowed_fillings::*,
    named_text::{is_text_of, text_has_runs},
    recurrent_call::*,
    recurrent_fillings::{lemma_does_the_step_known, step_known},
    text::file_lines::known,
};
use crate::why::EmitError;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_schema::data::{ContractWire, DeploymentWire, RegisteredSpecWire};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Sem, Tensor};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is said of the module alone
/// **The pinned kernels that the module calls gave what their statements say**, each of its calls
/// all eight: an attention that only reads gives each row the operator's value (`kernel_attends`),
/// also one with key heads, a window and a scale of its own (`kernel_attends_windowed`);
/// one that also stores the step's rows gives back the pool with these rows at their places and
/// nothing else changed (`kernel_stores`, in both readings), and attends over that pool
/// (`kernel_attends_behind`); so does one with key heads, a window and a scale of its own
/// (`kernel_stores_windowed`, `kernel_attends_windowed_behind`); a recurrent layer's step gives the
/// memories, the kept inputs and what the rows read (`kernel_does_the_step`); and a kernel of V4's
/// experts gives each row their sum (`kernel_adds_the_experts`). A statement says nothing of a
/// kernel with other operands than its own, nor of one that is not listed.
#[verifier::opaque]
pub open spec fn calls_keep(m: Module, rd: ByteReading) -> bool {
    &&& forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == rd.kernels && w.decode == decoded_by(rd)
            ==> #[trigger] kernel_attends(w, m.calls@[k])
    &&& forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == rd.kernels && w.decode == decoded_by(rd)
            ==> #[trigger] kernel_stores(w, m.calls@[k])
    &&& forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == rd.kernels && w.decode == decoded_by(rd)
            ==> #[trigger] kernel_attends_behind(w, m.calls@[k])
    &&& forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == rd.kernels && w.decode == decoded_by(rd)
            ==> #[trigger] kernel_does_the_step(w, m.calls@[k])
    &&& forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == rd.kernels && w.decode == decoded_by(rd)
            ==> #[trigger] kernel_attends_windowed(w, m.calls@[k])
    &&& forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == rd.kernels && w.decode == decoded_by(rd)
            ==> #[trigger] kernel_stores_windowed(w, m.calls@[k])
    &&& forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == rd.kernels && w.decode == decoded_by(rd)
            ==> #[trigger] kernel_attends_windowed_behind(w, m.calls@[k])
    &&& forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == rd.kernels && w.decode == decoded_by(rd)
            ==> #[trigger] kernel_adds_the_experts(w, m.calls@[k])
}

/// **What is believed of the kernels holds of what they give whatever is not known**: the reading
/// that a module has beside its lines ([`crate::proofs::text::file_lines`]) keeps the statements
/// that the kernels keep.
pub proof fn lemma_calls_keep_known(m: Module, rd: ByteReading)
    requires
        calls_keep(m, rd),
    ensures
        calls_keep(m, known(rd)),
{
    let kd = known(rd);
    reveal(calls_keep);
    assert(decoded_by(kd) =~= decoded_by(rd));
    assert forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == kd.kernels && w.decode == decoded_by(
            kd,
        ) implies #[trigger] kernel_attends(w, m.calls@[k]) by {
        let v = RunStart { kernels: rd.kernels, ..w };
        assert(kernel_attends(v, m.calls@[k]));
        lemma_attends_known(v, m.calls@[k]);
        assert(knowing(v) == w);
    }
    assert forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == kd.kernels && w.decode == decoded_by(
            kd,
        ) implies #[trigger] kernel_stores(w, m.calls@[k]) by {
        let v = RunStart { kernels: rd.kernels, ..w };
        assert(kernel_stores(v, m.calls@[k]));
        lemma_stores_known(v, m.calls@[k]);
        assert(knowing(v) == w);
    }
    assert forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == kd.kernels && w.decode == decoded_by(
            kd,
        ) implies #[trigger] kernel_attends_behind(w, m.calls@[k]) by {
        let v = RunStart { kernels: rd.kernels, ..w };
        assert(kernel_attends_behind(v, m.calls@[k]));
        lemma_attends_behind_known(v, m.calls@[k]);
        assert(knowing(v) == w);
    }
    assert forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == kd.kernels && w.decode == decoded_by(
            kd,
        ) implies #[trigger] kernel_attends_windowed(w, m.calls@[k]) by {
        let v = RunStart { kernels: rd.kernels, ..w };
        assert(kernel_attends_windowed(v, m.calls@[k]));
        lemma_attends_windowed_known(v, m.calls@[k]);
        assert(knowing(v) == w);
    }
    assert forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == kd.kernels && w.decode == decoded_by(
            kd,
        ) implies #[trigger] kernel_stores_windowed(w, m.calls@[k]) by {
        let v = RunStart { kernels: rd.kernels, ..w };
        assert(kernel_stores_windowed(v, m.calls@[k]));
        lemma_stores_windowed_known(v, m.calls@[k]);
        assert(knowing(v) == w);
    }
    assert forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == kd.kernels && w.decode == decoded_by(
            kd,
        ) implies #[trigger] kernel_attends_windowed_behind(w, m.calls@[k]) by {
        let v = RunStart { kernels: rd.kernels, ..w };
        assert(kernel_attends_windowed_behind(v, m.calls@[k]));
        lemma_attends_windowed_behind_known(v, m.calls@[k]);
        assert(knowing(v) == w);
    }
    assert forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == kd.kernels && w.decode == decoded_by(
            kd,
        ) implies #[trigger] kernel_does_the_step(w, m.calls@[k]) by {
        let v = RunStart { kernels: rd.kernels, ..w };
        assert(kernel_does_the_step(v, m.calls@[k]));
        lemma_does_the_step_known(v, m.calls@[k]);
        assert(step_known(v) == w);
    }
    assert forall|k: int, w: RunStart|
        0 <= k < m.calls@.len() && w.kernels == kd.kernels && w.decode == decoded_by(
            kd,
        ) implies #[trigger] kernel_adds_the_experts(w, m.calls@[k]) by {
        let v = RunStart { kernels: rd.kernels, ..w };
        assert(kernel_adds_the_experts(v, m.calls@[k]));
        lemma_adds_known(v, m.calls@[k]);
        assert(knowing(v) == w);
    }
}

/// **The module draws tokens**: a step of it makes a random number.
// verus-lint: allow(no-new-open-spec): the promise of a text, whose conditions a reader has to see
#[verifier::opaque]
pub open spec fn draws_tokens(m: Module) -> bool {
    exists|k: int| 0 <= k < m.steps@.len() && (#[trigger] m.steps@[k]).op is Luck
}

/// **The module takes a weight in codes**: one of its arrays is of the chip's own 8-bit float.
// verus-lint: allow(no-new-open-spec): the promise of a text, whose conditions a reader has to see
#[verifier::opaque]
pub open spec fn takes_codes(m: Module) -> bool {
    exists|a: int| 0 <= a < m.takes@.len() && (#[trigger] m.takes@[a]).array.element is F8E4M3Fn
}

/// **The module meets the contract**, for each model and each reading of bytes that the plan's
/// tables stand for, if the kernels that it calls keep to their statements (`calls_keep`); and, of
/// a module that draws tokens, if an f32 is read as its format is (`f32_is_its_format`). The
/// conditions can hold together, for any tables and any calls ([`crate::proofs::cases::pinned`]).
/// That the contract's facts about whole numbers hold afterwards is a part of what is promised, and
/// no condition: the check refuses a fact that it does not find.
///
/// It is [`super::unit_is_right`] without the notes: it says nothing of how it was shown.
///
/// Nobody asks here that bf16 is read as the format is: an exact run has to leave the very number,
/// and for most numbers that format has no bytes, so the half about numbers would say nothing
/// (`lemma_bf16_is_left_open` turns red if somebody does; that the half says something is
/// `the_numbers_half_says_something`).
// verus-lint: allow(no-new-open-spec): the promise of a text, whose conditions a reader has to see
#[verifier::opaque]
pub open spec fn module_is_right(
    m: Module,
    c: ContractWire,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
) -> bool {
    let (p, k) = (m.program(), read_contract(c));
    forall|sem: Sem, rd: ByteReading| #[trigger]
        reads_the_tables(sem, rd, ops, codecs) && calls_keep(m, rd) && (draws_tokens(m)
            ==> f32_is_its_format(rd)) ==> meets_unit(p, k, sem, rd, ops) && new_named_whole(p, k)
}

/// **Each pinned kernel that the module calls is one of the signed list**, by what it computes and
/// by the digest of its text (`is_signed`): of the list of the attentions and recurrent steps, or
/// of those of the attentions with a window or a scale of their own, which read or also store. What
/// is believed of a kernel is believed of these texts alone.
#[verifier::opaque]
pub open spec fn calls_listed(m: Module) -> bool {
    forall|k: int| 0 <= k < m.calls@.len() ==> is_signed((#[trigger] m.calls@[k]).kernel())
}

/// **The text is that of the module `m`, and `m` meets the contract** ([`module_is_right`]) if the
/// kernels that `m` calls keep to their statements. It names the module, the one that the check was
/// given, and never says that there is one: a text shows neither the role nor the digest of a
/// kernel, so another module with this text may call other kernels.
///
/// - **The text is, byte for byte, that of `m`** with each of its abbreviations written out as its
///   lines (`is_text_of`). That each abbreviation says what its lines give is a lemma for each of
///   them (`lemma_clamp_lines`). That the whole module says nothing else than its lines is proved
///   for the reading that knows no float ([`crate::proofs::text::file_lines`]), which is the one
///   that is believed of a file. For exact numbers it is a step by reading.
/// - **`m` is a finished module** (`m.right()`, a part of `is_text_of`): each output is a value of
///   it, and on every chip the arguments and results of the text are those that its data name, with
///   their types and with the argument whose memory each result goes into. Whoever says that a text
///   runs as its module asks this too, and it does not follow from the other lines.
/// - **The text begins with the program's data** (the mesh, and the slot of each array that it
///   takes and gives). They are what a start compares with the arrays of the plan's launch, so a
///   text that is right for other arrays does not pass there.
/// - **The kernels that it calls are the listed ones** (`calls_listed`), so a reader sees of which
///   digests something is believed.
/// - **Each clamp's result, and each value made of it, has one reader** (`clamps_read_once`). What
///   is believed of a file and its lines gives all readers of such a value one integer, and a
///   compiler that works a clamp out twice might show two readers two.
/// - **Each line gives elements of the type that it names** (`text_has_runs`), so what is believed
///   of a file and its lines is said of runs that there are.
/// - **Each format is one row of the table of codecs** (`one_row_each`). With two rows of one
///   format no reading of bytes would be the tables' (`reads_the_tables`), so [`module_is_right`]
///   would hold of any module and say nothing.
/// - **A text that draws has a row for f32 in that table.** Without one nobody could show that an
///   f32 is read as its format is, which [`module_is_right`] then takes for granted.
/// - **A text that takes a weight in codes has a row for its 8-bit floats and one for f32.**
///   Without them nothing says how a code and its scale are read.
// verus-lint: allow(no-new-open-spec): the promise of the check of a pinned text
// verus-lint: allow(bytes): a text is bytes, as its digest takes them
#[verifier::opaque]
pub open spec fn module_checked(
    m: Module,
    text: Seq<u8>,
    c: ContractWire,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
) -> bool {
    &&& one_row_each(codecs) && module_is_right(m, c, ops, codecs)
    &&& is_text_of(m, text) && text_has_runs(m, text) && calls_listed(m) && clamps_read_once(m)
    &&& draws_tokens(m) ==> has_row_of(codecs, Element::F32)
    &&& takes_codes(m) ==> has_row_of(codecs, Element::F8E4M3Fn) && has_row_of(codecs, Element::F32)
}

// ---------------------------------------------------------------- One statement of two calls
/// What a kernel's statement reads of a call is the same of both.
#[verifier::opaque]
spec fn one_statement(a: PinnedCall, b: PinnedCall) -> bool {
    &&& a.role == b.role && a.sha256@ == b.sha256@
    &&& a.inputs@.len() == b.inputs@.len() && forall|i: int|
        0 <= i < a.inputs@.len() ==> (#[trigger] a.inputs@[i]).spec() == b.inputs@[i].spec()
    &&& a.constants@.len() == b.constants@.len() && forall|i: int|
        0 <= i < a.constants@.len() ==> one_constant(#[trigger] a.constants@[i], b.constants@[i])
}

/// The two numbers inside a kernel are one, by name and value.
spec fn one_constant(x: (String, u64, u64), y: (String, u64, u64)) -> bool {
    x.0@ == y.0@ && x.1 == y.1 && x.2 == y.2
}

/// Then what is believed of the one is believed of the other.
proof fn lemma_one_statement(w: RunStart, a: PinnedCall, b: PinnedCall)
    requires
        one_statement(a, b),
        kernel_attends(w, b),
    ensures
        kernel_attends(w, a),
{
    reveal(one_statement);
    reveal(kernel_attends);
    assert(a.kernel() == b.kernel());
    assert(Seq::new(a.inputs@.len(), |i: int| a.inputs@[i].spec().shape) =~= Seq::new(
        b.inputs@.len(),
        |i: int| b.inputs@[i].spec().shape,
    ));
    assert forall|x: PagedCall| #[trigger] is_attention(a, x.z) implies is_attention(b, x.z) by {
        reveal(is_attention);
    }
    assert forall|x: PagedCall, i: int|
        0 <= i < x.xs.len() && x.xs.len() == a.inputs@.len() && (#[trigger] x.xs[i]).ty
            == a.inputs@[i].spec() implies x.xs[i].ty == b.inputs@[i].spec() by {}
}

/// What is believed of the one as an attention with a window or a scale of its own is believed of
/// the other.
proof fn lemma_one_windowed_statement(w: RunStart, a: PinnedCall, b: PinnedCall)
    requires
        one_statement(a, b),
        kernel_attends_windowed(w, b),
    ensures
        kernel_attends_windowed(w, a),
{
    reveal(one_statement);
    reveal(kernel_attends_windowed);
    assert(a.kernel() == b.kernel());
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(a.inputs@.len(), |i: int| of(a.inputs@[i].spec().shape));
    let others = Seq::new(b.inputs@.len(), |i: int| of(b.inputs@[i].spec().shape));
    assert(shapes =~= others) by {
        assert forall|i: int| 0 <= i < a.inputs@.len() implies shapes[i] == others[i] by {
            assert(a.inputs@[i].spec() == b.inputs@[i].spec());
        }
    }
    assert forall|x: WindowedCall| #[trigger] is_windowed(a, x) implies is_windowed(b, x) by {
        reveal(is_windowed);
    }
    assert forall|x: WindowedCall| #[trigger] x.typed(a) implies x.typed(b) by {
        reveal(WindowedCall::typed);
        assert forall|i: int| 0 <= i < x.call.xs.len() implies (#[trigger] x.call.xs[i]).ty
            == b.inputs@[i].spec() by {
            assert(a.inputs@[i].spec() == b.inputs@[i].spec());
        }
    }
}

/// What is believed of the one as a windowed attention that also stores is believed of the other.
proof fn lemma_one_windowed_storing(w: RunStart, a: PinnedCall, b: PinnedCall)
    requires
        one_statement(a, b),
        kernel_stores_windowed(w, b) && kernel_attends_windowed_behind(w, b),
    ensures
        kernel_stores_windowed(w, a) && kernel_attends_windowed_behind(w, a),
{
    lemma_one_storing(a, b);
    assert(a.kernel() == b.kernel()) by {
        reveal(one_statement);
    }
    assert forall|x: WindowedStoring| #[trigger]
        is_windowed_storing(a, x) implies is_windowed_storing(b, x) by {
        lemma_one_windowed_kind(a, b, x);
    }
    assert(windowed_keeps_the_rest(w, a)) by {
        reveal(windowed_keeps_the_rest);
    }
    assert(windowed_stores_numbers(w, a)) by {
        reveal(windowed_stores_numbers);
    }
    reveal(kernel_attends_windowed_behind);
}

/// Both are such a kernel, by their types and their text, or neither is.
proof fn lemma_one_windowed_kind(a: PinnedCall, b: PinnedCall, x: WindowedStoring)
    requires
        one_statement(a, b) && is_windowed_storing(a, x),
    ensures
        is_windowed_storing(b, x),
{
    reveal(one_statement);
    reveal(is_windowed_storing);
    assert(a.kernel() == b.kernel());
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(a.inputs@.len(), |i: int| of(a.inputs@[i].spec().shape));
    let others = Seq::new(b.inputs@.len(), |i: int| of(b.inputs@[i].spec().shape));
    assert(shapes.len() == 7);
    assert(shapes =~= others) by {
        assert forall|i: int| 0 <= i < a.inputs@.len() implies shapes[i] == others[i] by {
            assert(a.inputs@[i].spec() == b.inputs@[i].spec());
        }
    }
    assert(a.inputs@[1].spec() == b.inputs@[1].spec() && a.inputs@[2].spec() == b.inputs@[2].spec()
        && a.inputs@[3].spec() == b.inputs@[3].spec());
}

/// The two calls take the operands of a storing kernel, or neither does.
proof fn lemma_one_storing(a: PinnedCall, b: PinnedCall)
    requires
        one_statement(a, b),
    ensures
        forall|z: PagedSizes| #[trigger] is_storing(a, z) ==> is_storing(b, z),
        forall|x: StoringCall| #[trigger] x.typed(a) ==> x.typed(b),
{
    reveal(one_statement);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(a.inputs@.len(), |i: int| of(a.inputs@[i].spec().shape));
    let others = Seq::new(b.inputs@.len(), |i: int| of(b.inputs@[i].spec().shape));
    assert(shapes =~= others) by {
        assert forall|i: int| 0 <= i < a.inputs@.len() implies shapes[i] == others[i] by {
            assert(a.inputs@[i].spec() == b.inputs@[i].spec());
        }
    }
    assert forall|z: PagedSizes| #[trigger] is_storing(a, z) implies is_storing(b, z) by {
        reveal(is_storing);
        assert(shapes.len() == 7);
        assert(a.inputs@[1].spec() == b.inputs@[1].spec() && a.inputs@[2].spec()
            == b.inputs@[2].spec() && a.inputs@[3].spec() == b.inputs@[3].spec());
        assert(one_constant(a.constants@[0], b.constants@[0]));
    }
    assert forall|x: StoringCall| #[trigger] x.typed(a) implies x.typed(b) by {
        reveal(StoringCall::typed);
        assert forall|i: int| 0 <= i < x.xs.len() implies (#[trigger] x.xs[i]).ty
            == b.inputs@[i].spec() by {
            assert(a.inputs@[i].spec() == b.inputs@[i].spec());
        }
    }
}

/// What is believed of the one as a storing kernel is believed of the other.
proof fn lemma_one_storing_statement(w: RunStart, a: PinnedCall, b: PinnedCall)
    requires
        one_statement(a, b),
        kernel_stores(w, b) && kernel_attends_behind(w, b),
    ensures
        kernel_stores(w, a) && kernel_attends_behind(w, a),
{
    lemma_one_storing(a, b);
    assert(a.kernel() == b.kernel()) by {
        reveal(one_statement);
    }
    assert(kernel_keeps_the_rest(w, a)) by {
        reveal(kernel_keeps_the_rest);
    }
    assert(kernel_stores_numbers(w, a)) by {
        reveal(kernel_stores_numbers);
    }
    reveal(kernel_attends_behind);
}

/// What is believed of the one as a recurrent layer's step is believed of the other.
proof fn lemma_one_step_statement(w: RunStart, a: PinnedCall, b: PinnedCall)
    requires
        one_statement(a, b),
        kernel_does_the_step(w, b),
    ensures
        kernel_does_the_step(w, a),
{
    reveal(kernel_does_the_step);
    assert(a.kernel() == b.kernel() && a.inputs@.len() == b.inputs@.len()) by {
        reveal(one_statement);
    }
    assert forall|x: RecurrentCall, live: int, served: int| #[trigger]
        may_step(x, w, a, live, served) implies may_step(x, w, b, live, served) by {
        lemma_one_step(a, b, x);
    }
    assert(kernel_keeps_the_other_memories(w, a)) by {
        reveal(kernel_keeps_the_other_memories);
    }
    assert(kernel_moves_the_inputs(w, a)) by {
        reveal(kernel_moves_the_inputs);
    }
    assert(kernel_leaves_the_memories(w, a)) by {
        reveal(kernel_leaves_the_memories);
    }
    assert(kernel_reads_the_memories(w, a)) by {
        reveal(kernel_reads_the_memories);
    }
}

/// What is believed of the one as DeepSeek-V4's experts is believed of the other.
proof fn lemma_one_tiled_statement(w: RunStart, a: PinnedCall, b: PinnedCall)
    requires
        one_statement(a, b),
        kernel_adds_the_experts(w, b),
    ensures
        kernel_adds_the_experts(w, a),
{
    reveal(kernel_adds_the_experts);
    assert(a.kernel() == b.kernel()) by {
        reveal(one_statement);
    }
    assert forall|x: TiledCall, words: Seq<nat>, u: Tensor, r: int, e: int|
        w.exact && is_tiled(a, x) && 0 <= x.chip < w.chips && may_add(
            x,
            words,
            u,
            r,
            e,
        ) implies #[trigger] adds_up(w.kernels, a.kernel(), x, (words, u), (r, e)) by {
        lemma_one_tiled(a, b, x);
        assert(adds_up(w.kernels, b.kernel(), x, (words, u), (r, e)));
    }
}

/// The two calls take the operands of DeepSeek-V4's experts, or neither does.
proof fn lemma_one_tiled(a: PinnedCall, b: PinnedCall, x: TiledCall)
    requires
        one_statement(a, b),
        is_tiled(a, x),
    ensures
        is_tiled(b, x),
{
    reveal(one_statement);
    reveal(is_tiled);
    assert(a.kernel() == b.kernel());
    assert forall|i: int| 0 <= i < x.xs.len() implies (#[trigger] x.xs[i]).ty
        == b.inputs@[i].spec() by {
        assert(a.inputs@[i].spec() == b.inputs@[i].spec());
    }
}

/// The two calls take the operands of a recurrent layer's step, or neither does.
proof fn lemma_one_step(a: PinnedCall, b: PinnedCall, x: RecurrentCall)
    requires
        one_statement(a, b),
        is_recurrent(a, x.z) && x.typed(a),
    ensures
        is_recurrent(b, x.z) && x.typed(b),
{
    reveal(one_statement);
    reveal(is_recurrent);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(a.inputs@.len(), |i: int| of(a.inputs@[i].spec().shape));
    let others = Seq::new(b.inputs@.len(), |i: int| of(b.inputs@[i].spec().shape));
    let elements = Seq::new(a.inputs@.len(), |i: int| a.inputs@[i].spec().element);
    let other_elements = Seq::new(b.inputs@.len(), |i: int| b.inputs@[i].spec().element);
    assert forall|i: int| 0 <= i < a.inputs@.len() implies shapes[i] == others[i] && elements[i]
        == other_elements[i] by {
        assert(a.inputs@[i].spec() == b.inputs@[i].spec());
    }
    assert(shapes =~= others && elements =~= other_elements);
    assert(one_constant(a.constants@[0], b.constants@[0]));
    reveal(RecurrentCall::typed);
    assert forall|i: int| 0 <= i < x.xs.len() implies (#[trigger] x.xs[i]).ty
        == b.inputs@[i].spec() by {
        assert(a.inputs@[i].spec() == b.inputs@[i].spec());
    }
}

/// Whether the two digests are one.
fn same_digest(a: &[u8; 32], b: &[u8; 32]) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            forall|k: int| 0 <= k < i ==> #[trigger] a@[k] == b@[k],
        decreases 32 - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// Whether the types are the same, one by one.
fn same_types(a: &[Type], b: &[Type]) -> (r: bool)
    ensures
        r ==> a@.len() == b@.len() && forall|i: int|
            0 <= i < a@.len() ==> (#[trigger] a@[i]).spec() == b@[i].spec(),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() && a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] a@[k]).spec() == b@[k].spec(),
        decreases a@.len() - i,
    {
        if !same_element(a[i].element, b[i].element) || !same_shape(
            a[i].shape.as_slice(),
            b[i].shape.as_slice(),
        ) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether one statement is that of both calls.
fn has_one_statement(a: &PinnedCall, b: &PinnedCall) -> (r: bool)
    ensures
        r ==> one_statement(*a, *b),
{
    let role =
        matches!(
        (a.role, b.role),
        (CallRole::AttendPagedRead, CallRole::AttendPagedRead)
        | (CallRole::AttendPaged, CallRole::AttendPaged)
        | (CallRole::AttendRunsRead, CallRole::AttendRunsRead)
        | (CallRole::RecurrentStep, CallRole::RecurrentStep)
        | (CallRole::ExpertsTiled, CallRole::ExpertsTiled)
        | (CallRole::AttendLatentRead, CallRole::AttendLatentRead)
        | (CallRole::AttendLatentPart, CallRole::AttendLatentPart)
    );
    if !role || !same_digest(&a.sha256, &b.sha256) || !same_types(
        a.inputs.as_slice(),
        b.inputs.as_slice(),
    ) || a.constants.len() != b.constants.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.constants.len()
        invariant
            i <= a.constants@.len() && a.constants@.len() == b.constants@.len(),
            forall|k: int| 0 <= k < i ==> one_constant(#[trigger] a.constants@[k], b.constants@[k]),
        decreases a.constants@.len() - i,
    {
        let (x, y) = (&a.constants[i], &b.constants[i]);
        if !same_text(x.0.as_str(), y.0.as_str()) || x.1 != y.1 || x.2 != y.2 {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(one_statement);
    }
    true
}

// ---------------------------------------------------------------- The kernels of the notes
/// The kernel that a note names.
spec fn named_by(note: LoweringNote) -> Option<PinnedCall> {
    match note {
        LoweringNote::Attended { call, .. } => Some(call),
        LoweringNote::StoredAndAttended { call, .. } => Some(call),
        LoweringNote::Stepped { call, .. } => Some(call),
        LoweringNote::AttendedWindowed(n) => Some(n.call),
        LoweringNote::Tiled(n) => Some(n.call),
        LoweringNote::StoredWindowed(n) => Some(n.call),
        _ => None,
    }
}

/// Each kernel that a note names is one that the module calls.
#[verifier::opaque]
spec fn names_own_calls(notes: Seq<LoweringNote>, calls: Seq<PinnedCall>) -> bool {
    forall|n: int|
        0 <= n < notes.len() ==> (named_by(#[trigger] notes[n]) matches Some(call) ==> is_called(
            call,
            calls,
        ))
}

/// It is one of these.
spec fn is_called(call: PinnedCall, calls: Seq<PinnedCall>) -> bool {
    exists|k: int| 0 <= k < calls.len() && one_statement(call, #[trigger] calls[k])
}

/// Whether the call is one of these.
fn has_call(calls: &[PinnedCall], call: &PinnedCall) -> (r: bool)
    ensures
        r ==> is_called(*call, calls@),
{
    let mut k: usize = 0;
    while k < calls.len()
        invariant
            k <= calls@.len(),
        decreases calls@.len() - k,
    {
        if has_one_statement(call, &calls[k]) {
            proof {
                assert(one_statement(*call, calls@[k as int]));
            }
            return true;
        }
        k += 1;
    }
    false
}

/// The first note that names a kernel which the module does not call.
fn stranger(notes: &[LoweringNote], calls: &[PinnedCall]) -> (r: Option<usize>)
    ensures
        r is None ==> names_own_calls(notes@, calls@),
{
    let mut n: usize = 0;
    while n < notes.len()
        invariant
            n <= notes@.len(),
            forall|j: int|
                0 <= j < n ==> (named_by(#[trigger] notes@[j]) matches Some(call) ==> is_called(
                    call,
                    calls@,
                )),
        decreases notes@.len() - n,
    {
        let named = match &notes[n] {
            LoweringNote::Attended { call, .. } => Some(call),
            LoweringNote::StoredAndAttended { call, .. } => Some(call),
            LoweringNote::Stepped { call, .. } => Some(call),
            LoweringNote::AttendedWindowed(n) => Some(&n.call),
            LoweringNote::Tiled(n) => Some(&n.call),
            LoweringNote::StoredWindowed(n) => Some(&n.call),
            _ => None,
        };
        if let Some(call) = named {
            if !has_call(calls, call) {
                return Some(n);
            }
        }
        n += 1;
    }
    proof {
        reveal(names_own_calls);
    }
    None
}

/// **What the notes take for granted is what is believed of the module's own calls.**
proof fn lemma_own_calls(notes: Seq<LoweringNote>, m: Module, rd: ByteReading)
    requires
        names_own_calls(notes, m.calls@),
        calls_keep(m, rd),
    ensures
        kernels_keep(notes, rd),
{
    assert forall|n: int| 0 <= n < notes.len() implies (#[trigger] notes[n]).asks(rd) by {
        reveal(names_own_calls);
        if let Some(call) = named_by(notes[n]) {
            assert(is_called(call, m.calls@));
            let k = choose|k: int|
                0 <= k < m.calls@.len() && one_statement(call, #[trigger] m.calls@[k]);
            let own = m.calls@[k];
            assert forall|w: RunStart|
                w.kernels == rd.kernels && w.decode == decoded_by(
                    rd,
                ) implies #[trigger] kernel_attends(w, call) by {
                assert(kernel_attends(w, own)) by {
                    reveal(calls_keep);
                }
                lemma_one_statement(w, call, own);
            }
            assert forall|w: RunStart|
                w.kernels == rd.kernels && w.decode == decoded_by(
                    rd,
                ) implies #[trigger] kernel_attends_windowed(w, call) by {
                assert(kernel_attends_windowed(w, own)) by {
                    reveal(calls_keep);
                }
                lemma_one_windowed_statement(w, call, own);
            }
            assert forall|w: RunStart|
                #![trigger kernel_stores_windowed(w, call)]
                #![trigger kernel_attends_windowed_behind(w, call)]
                w.kernels == rd.kernels && w.decode == decoded_by(
                    rd,
                ) implies kernel_stores_windowed(w, call) && kernel_attends_windowed_behind(
                w,
                call,
            ) by {
                assert(kernel_stores_windowed(w, own) && kernel_attends_windowed_behind(w, own))
                    by {
                    reveal(calls_keep);
                }
                lemma_one_windowed_storing(w, call, own);
            }
            assert forall|w: RunStart|
                w.kernels == rd.kernels && w.decode == decoded_by(
                    rd,
                ) implies #[trigger] kernel_stores(w, call) by {
                assert(kernel_stores(w, own) && kernel_attends_behind(w, own)) by {
                    reveal(calls_keep);
                }
                lemma_one_storing_statement(w, call, own);
            }
            assert forall|w: RunStart|
                w.kernels == rd.kernels && w.decode == decoded_by(
                    rd,
                ) implies #[trigger] kernel_attends_behind(w, call) by {
                assert(kernel_stores(w, own) && kernel_attends_behind(w, own)) by {
                    reveal(calls_keep);
                }
                lemma_one_storing_statement(w, call, own);
            }
            assert forall|w: RunStart|
                w.kernels == rd.kernels && w.decode == decoded_by(
                    rd,
                ) implies #[trigger] kernel_does_the_step(w, call) by {
                assert(kernel_does_the_step(w, own)) by {
                    reveal(calls_keep);
                }
                lemma_one_step_statement(w, call, own);
            }
            assert forall|w: RunStart|
                w.kernels == rd.kernels && w.decode == decoded_by(
                    rd,
                ) implies #[trigger] kernel_adds_the_experts(w, call) by {
                assert(kernel_adds_the_experts(w, own)) by {
                    reveal(calls_keep);
                }
                lemma_one_tiled_statement(w, call, own);
            }
        }
    }
    reveal(kernels_keep);
}

/// Whether the module draws tokens.
fn is_drawing(m: &Module) -> (r: bool)
    ensures
        r == draws_tokens(*m),
{
    let mut k: usize = 0;
    while k < m.steps.len()
        invariant
            k <= m.steps@.len(),
            forall|j: int| 0 <= j < k ==> !((#[trigger] m.steps@[j]).op is Luck),
        decreases m.steps@.len() - k,
    {
        if matches!(m.steps[k].op, Operation::Luck) {
            proof {
                assert(m.steps@[k as int].op is Luck);
                reveal(draws_tokens);
            }
            return true;
        }
        k += 1;
    }
    proof {
        reveal(draws_tokens);
    }
    false
}

/// Whether the module takes a weight in codes.
fn is_taking_codes(m: &Module) -> (r: bool)
    ensures
        r == takes_codes(*m),
{
    let mut a: usize = 0;
    while a < m.takes.len()
        invariant
            a <= m.takes@.len(),
            forall|j: int| 0 <= j < a ==> !((#[trigger] m.takes@[j]).array.element is F8E4M3Fn),
        decreases m.takes@.len() - a,
    {
        if matches!(m.takes[a].array.element, Element::F8E4M3Fn) {
            proof {
                assert(m.takes@[a as int].array.element is F8E4M3Fn);
                reveal(takes_codes);
            }
            return true;
        }
        a += 1;
    }
    proof {
        reveal(takes_codes);
    }
    false
}

/// The first note that says that rows are drawn.
fn first_drawn(notes: &[LoweringNote]) -> (r: Option<usize>)
    ensures
        r is None ==> !rows_are_drawn(notes@),
{
    let mut n: usize = 0;
    while n < notes.len()
        invariant
            n <= notes@.len(),
            forall|j: int| 0 <= j < n ==> !(#[trigger] notes@[j]).draws(),
        decreases notes@.len() - n,
    {
        if matches!(&notes[n], LoweringNote::Chosen { read: Some(_), .. }) {
            return Some(n);
        }
        n += 1;
    }
    None
}

/// The first call of a kernel that is not on the signed list.
fn unlisted(calls: &[PinnedCall]) -> (r: Option<usize>)
    ensures
        r is None ==> forall|k: int|
            0 <= k < calls@.len() ==> is_signed((#[trigger] calls@[k]).kernel()),
{
    let mut k: usize = 0;
    while k < calls.len()
        invariant
            k <= calls@.len(),
            forall|j: int| 0 <= j < k ==> is_signed((#[trigger] calls@[j]).kernel()),
        decreases calls@.len() - k,
    {
        if !signed(&calls[k]) {
            return Some(k);
        }
        k += 1;
    }
    None
}

// ---------------------------------------------------------------- The check
/// Why a text is not shown to be right.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TextRefusal {
    /// Two rows of the table of codecs are of one format.
    TwoRows,
    /// The emitter makes no module of the unit.
    Emitted(EmitError),
    /// What the check of the module has against it.
    Checked(Vec<Unchecked>),
    /// The note of this number names a kernel that the module does not call.
    Kernel(usize),
    /// The note of this number says that rows are drawn, and the module draws none.
    NoDraw(usize),
    /// The module draws tokens, and the table of codecs has no row for f32.
    NoFloats,
    /// The module takes a weight in codes, and the table of codecs has no row for f8E4M3FN or none
    /// for f32.
    NoCodes,
    /// The kernel that the module calls as its call of this number is not on the signed list: its
    /// text has another digest, or the digest is that of a kernel which computes something else.
    Unlisted(usize),
    /// A value that is made of a clamp's result has two readers, or none.
    Readers(EmitError),
    /// A line of the text gives elements of another type than it names, or a result is a chip's own
    /// number.
    NoRun,
    /// The module's text is another: the first byte in which the two differ, or where the shorter
    /// one ends.
    OtherText(usize),
}

/// **Whether the module meets the contract**, by the check of its unit and with its own calls.
#[allow(clippy::ptr_arg, reason = "the check reads the list")]
pub fn check_module(
    made: &NotedModule,
    who: &WhoHasWhat,
    contract: &ContractWire,
    ops: &[RegisteredSpecWire],
    codecs: &Vec<RegisteredSpecWire>,
) -> (r: Result<(), TextRefusal>)
    ensures
        r is Ok ==> module_is_right(made.it(), *contract, ops@, codecs@),
{
    let against = refusals(made, contract, ops, codecs, who);
    if !against.is_empty() {
        return Err(TextRefusal::Checked(against));
    }
    if let Some(n) = stranger(made.notes().as_slice(), made.module().calls.as_slice()) {
        return Err(TextRefusal::Kernel(n));
    }
    if !is_drawing(made.module()) {
        if let Some(n) = first_drawn(made.notes().as_slice()) {
            return Err(TextRefusal::NoDraw(n));
        }
    }
    proof {
        let (m, c) = (made.it(), *contract);
        let (p, k) = (m.program(), read_contract(c));
        reveal(module_is_right);
        assert forall|sem: Sem, rd: ByteReading| #[trigger]
            reads_the_tables(sem, rd, ops@, codecs@) && calls_keep(m, rd) && (draws_tokens(m)
                ==> f32_is_its_format(rd)) implies meets_unit(p, k, sem, rd, ops@)
            && new_named_whole(p, k) by {
            lemma_own_calls(made.noted(), m, rd);
        }
    }
    Ok(())
}

/// The first byte in which the two differ, or where the shorter one ends.
fn first_difference(a: &[u8], b: &[u8]) -> (r: Option<usize>)
    ensures
        r is None ==> a@ == b@,
{
    let mut i: usize = 0;
    while i < a.len() && i < b.len()
        invariant
            i <= a@.len() && i <= b@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] a@[k] == b@[k],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return Some(i);
        }
        i += 1;
    }
    if a.len() != b.len() {
        return Some(i);
    }
    proof {
        assert(a@ =~= b@);
    }
    None
}

/// **Whether a text is that of the module which it is given, and that module right for a contract**
/// (`module_checked`): `made` is what the emitter makes of the unit, which whoever calls hands
/// over; that it is that unit's need not be believed, since the module is checked against the
/// contract here. All that is not shown is named, and an empty list is the yes.
#[allow(clippy::ptr_arg, reason = "the check reads the list")]
pub fn check_text(
    text: &[u8],
    made: NotedModule,
    who: &WhoHasWhat,
    contract: &ContractWire,
    ops: &[RegisteredSpecWire],
    codecs: &Vec<RegisteredSpecWire>,
) -> (r: Vec<TextRefusal>)
    ensures
        r@.len() == 0 ==> module_checked(made.it(), text@, *contract, ops@, codecs@),
{
    let ghost m = made.it();
    // Whoever has the types has it that the module is a finished one.
    let _ = made.types();
    let mut against: Vec<TextRefusal> = Vec::new();
    if !has_one_row_each(codecs) {
        against.push(TextRefusal::TwoRows);
        return against;
    }
    if is_drawing(made.module()) && !has_f32_row(codecs.as_slice()) {
        against.push(TextRefusal::NoFloats);
    }
    if is_taking_codes(made.module()) && !(has_code_row(codecs.as_slice()) && has_f32_row(
        codecs.as_slice(),
    )) {
        against.push(TextRefusal::NoCodes);
    }
    if let Err(why) = check_module(&made, who, contract, ops, codecs) {
        against.push(why);
    }
    if let Some(k) = unlisted(made.module().calls.as_slice()) {
        against.push(TextRefusal::Unlisted(k));
    }
    if let Err(why) = made.module().clamps_have_one_reader() {
        against.push(TextRefusal::Readers(why));
    }
    match made.into_module().text_and_runs() {
        Err(why) => against.push(TextRefusal::Emitted(why)),
        Ok((own, runs)) => {
            if !runs {
                against.push(TextRefusal::NoRun);
            }
            if let Some(at) = first_difference(own.as_slice(), text) {
                against.push(TextRefusal::OtherText(at));
            }
        },
    }
    proof {
        if against@.len() == 0 {
            assert(is_text_of(m, text@)) by {
                reveal(is_text_of);
            }
            assert(text_has_runs(m, text@)) by {
                reveal(text_has_runs);
            }
            assert(calls_listed(m)) by {
                reveal(calls_listed);
            }
            reveal(module_checked);
        }
    }
    against
}

} // verus!
/// **What the two conditions on a text's lines have against the text of `module`**, by the code of
/// [`check_text`]: a clamp whose result is not read once ([`TextRefusal::Readers`]), and a line
/// that gives elements of another type than it names ([`TextRefusal::NoRun`]). It says nothing of
/// the contract, and is quick: for whoever asks it of all texts of a model.
#[must_use]
pub fn refused_by_its_lines(module: &Module) -> Vec<TextRefusal> {
    let mut against = Vec::new();
    if let Err(why) = module.clamps_have_one_reader() {
        against.push(TextRefusal::Readers(why));
    }
    match module.clone().text_and_runs() {
        Err(why) => against.push(TextRefusal::Emitted(why)),
        Ok((_, runs)) if !runs => against.push(TextRefusal::NoRun),
        Ok(_) => {}
    }
    against
}

/// **What is not shown of `text` as the program of unit `unit` of plan `plan`**: the unit is
/// emitted again, by the plan's own contract, and goes with the text into [`check_text`]. An empty
/// list is the yes, and says it of the module that was emitted (`module_checked`).
#[must_use]
pub fn check_pinned(
    deployment: &DeploymentWire,
    (plan, unit): (u64, u64),
    arrays: &BufferArrays,
    mesh: MeshShape,
    calls: &PinnedCalls,
    text: &[u8],
) -> Vec<TextRefusal> {
    let (made, who) = match crate::emit_with_notes(deployment, plan, unit, arrays, mesh, calls) {
        Ok(made) => made,
        Err(why) => return vec![TextRefusal::Emitted(why)],
    };
    // The emitter has read this contract, so it is there.
    let of = deployment.plans[plan as usize].units[unit as usize].contract;
    let contract = &deployment.contracts[of.0 as usize];
    let policy = &deployment.policy;
    check_text(text, made, &who, contract, &policy.ops, &policy.codecs)
}

#[cfg(test)]
mod tests;
