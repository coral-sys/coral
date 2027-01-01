//! **What a finished module is** (`Module::program`): the program that the statement speaks of,
//! read off the module's own fields, and what its two lists of arrays owe the text (`border_is`).
//!
//! The plan speaks of arrays on a mesh and the text of one chip's arguments and results by their
//! numbers. `Module::right` says that the two agree on every chip: argument `v` of the text is the
//! chip's `v`-th array and of its type, so is each result, and a result goes into an argument's
//! memory exactly where the plan says so. `ModuleBuilder::finish` promises it.
use crate::ir::Module;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::border::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::made;
#[cfg(verus_keep_ghost)]
use crate::meaning::{values, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The plan's data, for what is
// said of a program
/// An array of the plan's data.
// verus-lint: allow(no-new-open-spec): one view of the plan's data, which every proof about a border unfolds
pub open spec fn array_of(a: ProgramArrayWire) -> Array {
    Array {
        ty: Ty { element: a.element, shape: a.shape@ },
        place: match a.place {
            ProgramPlaceWire::OnChip(c) => ChipPlace::On(c as int),
            ProgramPlaceWire::Whole => ChipPlace::Everywhere,
            ProgramPlaceWire::Cut { axis, parts } => ChipPlace::Parts(axis as int, parts as int),
        },
    }
}

/// An argument of the plan's data.
// verus-lint: allow(no-new-open-spec): one view of the plan's data, which every proof about a border unfolds
pub open spec fn taken_of(t: ProgramTakesWire) -> ProgramTaken {
    ProgramTaken { array: array_of(t.array), slot: t.slot as int }
}

/// Where a result of the plan's data lies.
// verus-lint: allow(no-new-open-spec): one view of the plan's data, which every proof about a border unfolds
pub open spec fn result_place(r: ProgramResultWire) -> ResultPlace {
    match r {
        ProgramResultWire::InPlace(t) => ResultPlace::InPlace(t as int),
        ProgramResultWire::Fresh(slot) => ResultPlace::Fresh(slot as int),
    }
}

/// A result of the plan's data.
// verus-lint: allow(no-new-open-spec): one view of the plan's data, which every proof about a border unfolds
pub open spec fn given_of(g: ProgramGivesWire) -> ProgramGiven {
    ProgramGiven { array: array_of(g.array), into: result_place(g.into) }
}

/// The arrays of these arguments.
// verus-lint: allow(no-new-open-spec): one view of the plan's data, which every proof about a border unfolds
pub open spec fn arrays_taken(takes: Seq<ProgramTakesWire>) -> Seq<Array> {
    takes.map_values(|t: ProgramTakesWire| array_of(t.array))
}

/// The arrays of these results.
// verus-lint: allow(no-new-open-spec): one view of the plan's data, which every proof about a border unfolds
pub open spec fn arrays_given(gives: Seq<ProgramGivesWire>) -> Seq<Array> {
    gives.map_values(|g: ProgramGivesWire| array_of(g.array))
}

/// Types, for what is said of a program.
// verus-lint: allow(no-new-open-spec): one view of types, which every proof about a border unfolds
pub open spec fn specs(ts: Seq<Type>) -> Seq<Ty> {
    ts.map_values(|t: Type| t.spec())
}

// ---------------------------------------------------------------- What the arrays owe the text
/// The array lies on chips of the mesh, and a cut one in parts that are equal and fill it.
// verus-lint: allow(no-new-open-spec): what a finished module promises, which a reader has to see
pub open spec fn fits_mesh(a: Array, chips: int) -> bool {
    match a.place {
        ChipPlace::On(c) => 0 <= c < chips,
        ChipPlace::Everywhere => true,
        ChipPlace::Parts(axis, parts) => 0 <= axis < a.ty.shape.len() && parts > 0 && chips % parts
            == 0 && a.ty.shape[axis] as int % parts == 0,
    }
}

/// Each of them does.
#[verifier::opaque]
pub open spec fn all_fit(arrays: Seq<Array>, chips: int) -> bool {
    forall|t: int| 0 <= t < arrays.len() ==> fits_mesh(#[trigger] arrays[t], chips)
}

/// What chip `c` has of `arrays` is of these types, one after another.
#[verifier::opaque]
pub open spec fn own_types_are(arrays: Seq<Array>, c: int, tys: Seq<Ty>) -> bool {
    let own = those_on(arrays, c);
    &&& own.len() == tys.len()
    &&& forall|v: int| 0 <= v < own.len() ==> own_type(arrays[own[v]]) == #[trigger] tys[v]
}

/// **One text for all chips**: what each chip has of `arrays` is of these types.
#[verifier::opaque]
pub open spec fn types_on_all(arrays: Seq<Array>, chips: int, tys: Seq<Ty>) -> bool {
    forall|c: int| 0 <= c < chips ==> #[trigger] own_types_are(arrays, c, tys)
}

/// Result `g`, if it goes into an argument's memory, is the array of that argument, which was given
/// for good, and of integers.
// verus-lint: allow(no-new-open-spec): what a finished module promises, which a reader has to see
pub open spec fn goes_back(
    takes: Seq<ProgramTakesWire>,
    gives: Seq<ProgramGivesWire>,
    g: int,
) -> bool {
    match gives[g].into {
        ProgramResultWire::InPlace(t) => t < takes.len() && takes[t as int].donated && array_of(
            takes[t as int].array,
        ) == array_of(gives[g].array) && !float_format(gives[g].array.element),
        ProgramResultWire::Fresh(_) => true,
    }
}

/// No two results go to one place.
#[verifier::opaque]
pub open spec fn go_apart(gives: Seq<ProgramGivesWire>) -> bool {
    forall|g: int, h: int|
        0 <= g < h < gives.len() ==> (#[trigger] gives[g]).into != (#[trigger] gives[h]).into
}

/// Some result goes into the memory of argument `t`.
#[verifier::opaque]
pub open spec fn comes_back(gives: Seq<ProgramGivesWire>, t: int) -> bool {
    exists|g: int|
        0 <= g < gives.len() && result_place((#[trigger] gives[g]).into) == ResultPlace::InPlace(t)
}

/// **What the program was given for good, and that alone, it gives back**: a result that goes into
/// an argument's memory is the same array, of integers, no two results go to one place, and no
/// argument that was given for good is kept.
#[verifier::opaque]
pub open spec fn gives_back(takes: Seq<ProgramTakesWire>, gives: Seq<ProgramGivesWire>) -> bool {
    &&& forall|g: int| 0 <= g < gives.len() ==> #[trigger] goes_back(takes, gives, g)
    &&& go_apart(gives)
    &&& forall|t: int| 0 <= t < takes.len() && takes[t].donated ==> #[trigger] comes_back(gives, t)
}

/// Result `o` of the text goes into the memory of argument `at` of the text, on chip `c`, if the
/// plan's result is written over that chip's argument, and into none if it has a place of its own.
// verus-lint: allow(no-new-open-spec): what a finished module promises, which a reader has to see
pub open spec fn goes_into(
    takes: Seq<ProgramTakesWire>,
    gives: Seq<ProgramGivesWire>,
    c: int,
    o: int,
    at: Option<usize>,
) -> bool {
    let own = those_on(arrays_taken(takes), c);
    match result_place(gives[those_on(arrays_given(gives), c)[o]].into) {
        ResultPlace::InPlace(t) => at matches Some(i) && i < own.len() && own[i as int] == t,
        ResultPlace::Fresh(_) => at is None,
    }
}

/// The results of the text go where the plan's go, on chip `c`.
#[verifier::opaque]
pub open spec fn all_go_into(
    takes: Seq<ProgramTakesWire>,
    gives: Seq<ProgramGivesWire>,
    c: int,
    in_place: Seq<Option<usize>>,
) -> bool {
    &&& in_place.len() == those_on(arrays_given(gives), c).len()
    &&& forall|o: int|
        0 <= o < in_place.len() ==> goes_into(takes, gives, c, o, #[trigger] in_place[o])
}

/// **The border of the text is the plan's, on every chip**: there are chips, and no more than the
/// plan's data can say, the types of its arguments and its
/// results, and which argument's memory each result goes into.
#[verifier::opaque]
pub open spec fn border_is(
    chips: int,
    takes: Seq<ProgramTakesWire>,
    gives: Seq<ProgramGivesWire>,
    inputs: Seq<Ty>,
    outputs: Seq<Ty>,
    in_place: Seq<Option<usize>>,
) -> bool {
    &&& 0 < chips <= u32::MAX
    &&& all_fit(arrays_taken(takes), chips) && types_on_all(arrays_taken(takes), chips, inputs)
    &&& all_fit(arrays_given(gives), chips) && types_on_all(arrays_given(gives), chips, outputs)
    &&& gives_back(takes, gives)
    &&& forall|c: int| 0 <= c < chips ==> #[trigger] all_go_into(takes, gives, c, in_place)
}

// ---------------------------------------------------------------- The module
/// Input `v` of a program, of type `to`: what it starts from.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn input(v: int, to: Ty) -> HloMeaning {
    |w: RunStart| made(w, to, w.inputs[v])
}

impl Module {
    /// All values of the module in one run.
    // verus-lint: allow(no-new-open-spec): what a finished module is, which a reader has to see
    pub open spec fn all_values(self, w: RunStart) -> Seq<crate::meaning::ops::HloValue> {
        values(w, specs(self.inputs@), self.calls@, self.steps@)
    }

    /// What value `v` of the module is.
    // verus-lint: allow(no-new-open-spec): what a finished module is, which a reader has to see
    pub open spec fn m(self, v: Val) -> HloMeaning {
        |w: RunStart| self.all_values(w)[v.0 as int]
    }

    /// **The program that the module is.**
    // verus-lint: allow(no-new-open-spec): what a finished module is, which a reader has to see
    pub open spec fn program(self) -> Program {
        Program {
            chips: self.chips as nat,
            takes: self.takes@.map_values(|t: ProgramTakesWire| taken_of(t)),
            outputs: self.outputs@.map_values(|v: Val| self.m(v)),
            gives: self.gives@.map_values(|g: ProgramGivesWire| given_of(g)),
        }
    }

    /// Each output is a value of the module, and the border of the text is the plan's, the types of
    /// the outputs' values among it.
    #[verifier::opaque]
    pub open spec fn right_in(self, w: RunStart) -> bool {
        &&& forall|o: int|
            0 <= o < self.outputs@.len() ==> (#[trigger] self.outputs@[o]).0 < self.all_values(
                w,
            ).len()
        &&& border_is(
            self.chips as int,
            self.takes@,
            self.gives@,
            specs(self.inputs@),
            self.outputs@.map_values(|v: Val| self.m(v)(w).ty),
            self.in_place@,
        )
    }

    /// **The text is the program**, whatever it starts from.
    #[verifier::opaque]
    pub open spec fn right(self) -> bool {
        forall|w: RunStart| #[trigger] self.right_in(w)
    }
}

// ---------------------------------------------------------------- Which arrays a chip has
/// The arrays that lie on a chip are of the list, and are all of them that do; each stands once, in
/// the list's order.
pub proof fn lemma_those_on(arrays: Seq<Array>, c: int)
    ensures
        forall|v: int|
            0 <= v < those_on(arrays, c).len() ==> 0 <= #[trigger] those_on(arrays, c)[v]
                < arrays.len() && lies_on(arrays[those_on(arrays, c)[v]], c),
        forall|t: int|
            0 <= t < arrays.len() && lies_on(#[trigger] arrays[t], c) ==> those_on(
                arrays,
                c,
            ).contains(t),
        forall|v: int, u: int|
            0 <= v < u < those_on(arrays, c).len() ==> #[trigger] those_on(arrays, c)[v]
                < #[trigger] those_on(arrays, c)[u],
    decreases arrays.len(),
{
    if arrays.len() > 0 {
        let front = arrays.drop_last();
        let (own, before, n) = (those_on(arrays, c), those_on(front, c), arrays.len() - 1);
        lemma_those_on(front, c);
        assert forall|v: int| 0 <= v < own.len() implies 0 <= #[trigger] own[v] < arrays.len()
            && lies_on(arrays[own[v]], c) by {
            if v < before.len() {
                assert(own[v] == before[v]);
                assert(front[before[v]] == arrays[before[v]]);
            }
        }
        assert forall|t: int|
            0 <= t < arrays.len() && lies_on(#[trigger] arrays[t], c) implies own.contains(t) by {
            if t < n {
                assert(front[t] == arrays[t]);
                let v = choose|v: int| 0 <= v < before.len() && before[v] == t;
                assert(own[v] == t);
            } else {
                assert(own[own.len() - 1] == t);
            }
        }
        assert forall|v: int, u: int| 0 <= v < u < own.len() implies #[trigger] own[v]
            < #[trigger] own[u] by {
            assert(own[v] == before[v]);
            if u < before.len() {
                assert(own[u] == before[u]);
            }
        }
    }
}

/// Array `v` of chip `c` is one of the list that lies there.
proof fn lemma_own_place(arrays: Seq<Array>, c: int, v: int)
    requires
        0 <= v < those_on(arrays, c).len(),
    ensures
        0 <= those_on(arrays, c)[v] < arrays.len(),
        lies_on(arrays[those_on(arrays, c)[v]], c),
{
    lemma_those_on(arrays, c);
}

/// An array that lies on chip `c` is one of the chip's.
proof fn lemma_is_own(arrays: Seq<Array>, c: int, t: int)
    requires
        0 <= t < arrays.len(),
        lies_on(arrays[t], c),
    ensures
        those_on(arrays, c).contains(t),
{
    lemma_those_on(arrays, c);
}

/// A mesh with a chip leaves one choice of types.
pub proof fn lemma_types_once(arrays: Seq<Array>, chips: int, a: Seq<Ty>, b: Seq<Ty>)
    requires
        chips > 0,
        types_on_all(arrays, chips, a),
        types_on_all(arrays, chips, b),
    ensures
        a == b,
{
    reveal(types_on_all);
    reveal(own_types_are);
    assert(own_types_are(arrays, 0, a) && own_types_are(arrays, 0, b));
    let own = those_on(arrays, 0);
    assert forall|v: int| 0 <= v < a.len() implies a[v] == b[v] by {
        assert(own_type(arrays[own[v]]) == a[v]);
        assert(own_type(arrays[own[v]]) == b[v]);
    }
    assert(a =~= b);
}

/// An argument that a result of chip `c` is written over is one of the chip's own.
pub proof fn lemma_given_back_there(
    takes: Seq<ProgramTakesWire>,
    gives: Seq<ProgramGivesWire>,
    c: int,
    o: int,
)
    requires
        gives_back(takes, gives),
        0 <= o < those_on(arrays_given(gives), c).len(),
    ensures
        0 <= those_on(arrays_given(gives), c)[o] < gives.len(),
        result_place(gives[those_on(arrays_given(gives), c)[o]].into) matches ResultPlace::InPlace(
            t,
        ) ==> those_on(arrays_taken(takes), c).contains(t),
{
    let g = those_on(arrays_given(gives), c)[o];
    lemma_own_place(arrays_given(gives), c, o);
    assert(goes_back(takes, gives, g)) by {
        reveal(gives_back);
    }
    if let ResultPlace::InPlace(t) = result_place(gives[g].into) {
        assert(arrays_taken(takes)[t] == arrays_given(gives)[g]);
        lemma_is_own(arrays_taken(takes), c, t);
    }
}

/// A finished module gives each argument that was given for good back as the array that it was, of
/// integers.
pub proof fn lemma_right_gives_back(module: Module)
    requires
        module.right(),
    ensures
        forall|g: int|
            0 <= g < module.gives@.len() ==> #[trigger] goes_back(module.takes@, module.gives@, g),
{
    let w: RunStart = arbitrary();
    reveal(Module::right);
    assert(module.right_in(w));
    reveal(Module::right_in);
    reveal(border_is);
    reveal(gives_back);
}

/// The plan's data can say how many chips run a right module: `ModuleBuilder::new` refuses more.
pub proof fn lemma_right_chips(module: Module)
    requires
        module.right(),
    ensures
        0 < module.chips <= u32::MAX,
{
    let w: RunStart = arbitrary();
    reveal(Module::right);
    assert(module.right_in(w));
    reveal(Module::right_in);
    reveal(border_is);
}

} // verus!
