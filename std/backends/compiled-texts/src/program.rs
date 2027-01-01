//! **The backend and the emitter mean one program, if one text says the data of both**
//! (`lemma_one_program`): the backend holds each launch to the plan's data of the program, and a
//! finished module takes and gives the arrays of its own. Then every launch by these data is one
//! that the emitter's statement speaks of (`theorem_module_launched`).
//! - The start asks of each text that its first lines say the data it works with (`check_head`).
//! - The emitter puts the module's own data there in checked code (`Module::headed`), and
//!   `Module::text` returns those bytes.
//! - One text says one data (`theorem_one_text_one_data`, all in `plan/program-head`).
//!
//! Left: that the text of the start is one that `Module::text` returned, which its pinned digest
//! does not say.
#[cfg(verus_keep_ghost)]
use crate::launch::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::receives;
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::ir::Module;
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::meaning::{border::*, num::width, ops::volume, unit::*};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::proofs::module::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::{ProgramArrayWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::{
    lemma_said_the_same, one_array, said_by, text_says, theorem_one_text_one_data,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_nonnegative};
use vstd::prelude::*;

verus! {

/// The lengths of a shape, as the backend multiplies them: from the bytes of one element on.
proof fn lemma_product(shape: Seq<u64>, one: nat)
    ensures
        volume(shape) >= 0,
        shape.map_values(|n: u64| n as nat).fold_left(one, |n: nat, d: nat| n * d) == volume(shape)
            * one,
    decreases shape.len(),
{
    let dims = shape.map_values(|n: u64| n as nat);
    let times = |n: nat, d: nat| n * d;
    if shape.len() > 0 {
        let front = shape.drop_last();
        lemma_product(front, one);
        assert(dims.drop_last() =~= front.map_values(|n: u64| n as nat));
        let (v, last) = (volume(front), shape.last() as int);
        assert(dims.fold_left(one, times) == dims.drop_last().fold_left(one, times) * last);
        lemma_mul_nonnegative(v, last);
        lemma_mul_is_associative(v, one as int, last);
        lemma_mul_is_commutative(one as int, last);
        lemma_mul_is_associative(v, last, one as int);
        assert((v * one) * last == (v * last) * one);
    }
}

/// An array has as many bytes in the backend's words as in the statement's.
pub(crate) proof fn lemma_as_long(slot: int, a: ProgramArrayWire, mesh: int)
    ensures
        as_long(port_of(slot, a, mesh), array_of(a).ty),
{
    lemma_product(a.shape@, width(a.element));
}

/// The port of an array that is not cut is that array, of the same format and shape and on the same
/// chips. For a cut one the backend has no words.
proof fn lemma_is_array(slot: int, a: ProgramArrayWire, mesh: int)
    requires
        is_whole(a.place),
    ensures
        is_array(port_of(slot, a, mesh), array_of(a), mesh),
{
    reveal(is_array);
    assert(kind_of(a).dims =~= kind_in(array_of(a).ty).dims);
}

/// Two arrays of which the plan's data say the same are one array for the statement.
proof fn lemma_one_array(a: ProgramArrayWire, b: ProgramArrayWire)
    requires
        one_array(a, b),
    ensures
        array_of(a) == array_of(b),
{
}

/// **The two mean one program**, if the plan's data of it and the module's own say the same. Its
/// arguments are whole and its results lie on one chip each (`ported`): that is no assumption of
/// the claim, since checked code establishes it of every program at the start (`all_ported`,
/// `std/backends/compiled/src/seam/life.rs`).
pub proof fn lemma_one_program(wire: ProgramWire, own: ProgramWire, file: Seq<u8>, module: Module)
    requires
        module.right(),
        ported(wire),
        module.has_data(own),
        said_by(wire) == said_by(own),
    ensures
        one_program(data_of(wire, file), module.program()),
{
    let (d, p, mesh) = (data_of(wire, file), module.program(), wire.mesh as int);
    lemma_right_gives_back(module);
    lemma_said_the_same(wire, own);
    assert forall|t: int| 0 <= t < p.takes.len() implies #[trigger] p.takes[t].array == array_of(
        wire.takes@[t].array,
    ) by {
        lemma_one_array(wire.takes@[t].array, own.takes@[t].array);
    }
    assert forall|g: int| 0 <= g < p.gives.len() implies #[trigger] p.gives[g].array == array_of(
        wire.gives@[g].array,
    ) by {
        lemma_one_array(wire.gives@[g].array, own.gives@[g].array);
    }
    assert(same_arrays(d, p)) by {
        reveal(same_arrays);
        reveal(ported);
        assert forall|t: int| 0 <= t < p.takes.len() implies is_array(
            #[trigger] d.takes[t],
            p.takes[t].array,
            d.chips,
        ) by {
            lemma_is_array(wire.takes@[t].slot as int, wire.takes@[t].array, mesh);
        }
        assert forall|g: int| 0 <= g < p.gives.len() implies is_array(
            #[trigger] d.gives[g],
            p.gives[g].array,
            d.chips,
        ) by {
            lemma_is_array(slot_of_result(wire, g), wire.gives@[g].array, mesh);
        }
    }
    reveal(one_memory);
    assert forall|t: int| 0 <= t < p.takes.len() implies as_long(
        #[trigger] d.takes[t],
        p.takes[t].array.ty,
    ) && d.takes[t].slot == p.takes[t].slot by {
        assert(wire.takes@[t].slot == own.takes@[t].slot);
        lemma_as_long(wire.takes@[t].slot as int, wire.takes@[t].array, mesh);
    }
    assert forall|g: int| 0 <= g < p.gives.len() implies as_long(
        #[trigger] d.gives[g],
        p.gives[g].array.ty,
    ) && (match p.gives[g].into {
        ResultPlace::InPlace(t) => 0 <= t < p.takes.len() && d.in_place[g] == Some(t),
        ResultPlace::Fresh(slot) => d.in_place[g] is None && d.gives[g].slot == slot,
    }) by {
        assert(wire.gives@[g].into == own.gives@[g].into);
        assert(goes_back(module.takes@, module.gives@, g));
        lemma_as_long(slot_of_result(wire, g), wire.gives@[g].array, mesh);
    }
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **Every launch of a text that a finished module says is one that the emitter's statement speaks
/// of.** What is asked: the first lines of `text` say the data which the start works with
/// (`check_head` promises it) and the module's own (`Module::headed` promises it); and `ported` as
/// above. That the start's text is one that `Module::text` returned is not proved.
pub proof fn theorem_module_launched(
    text: Seq<u8>,
    wire: ProgramWire,
    file: Seq<u8>,
    module: Module,
    k: KernelContract,
    made: MadeLaunch,
)
    requires
        module.right(),
        ported(wire),
        text_says(text, wire),
        module.says(text),
        one_launch(k),
        receives(k.events[0], made.args, made.on),
        lies_right(data_of(wire, file), made.on, made.note, made.ran),
        ints_hold(k.events[0].int_pre, made.on.m, made.args),
    ensures
        launched(module.program(), k, made.args, made.on.m),
{
    reveal(Module::says);
    let own = choose|own: ProgramWire| #[trigger] module.has_data(own) && text_says(text, own);
    theorem_one_text_one_data(text, wire, own);
    lemma_one_program(wire, own, file, module);
    theorem_launched(data_of(wire, file), module.program(), k, made);
}

} // verus!
