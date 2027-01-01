//! Arrays: what the memory under a program's pointers holds, and how it lies on the chips. The
//! types of a program's arguments and results are the plan's data ([`coral_plan_schema::program`]);
//! here is what the emitter works out from them.
pub use crate::ids::MeshShape;
use crate::builder::{copied, refuse, same_element, same_shape, same_types};
use crate::ir::{is_float, Type};
#[cfg(verus_keep_ghost)]
use crate::meaning::border::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::*;
use crate::why::EmitError;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// A value in `parts` equal parts along `axis`, with as many copies of each as it takes to fill the
/// mesh: chip `c` has part `c * parts / chips`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cut {
    /// The dimension.
    pub axis: usize,
    /// How many parts; they divide the number of chips.
    pub parts: u64,
}

} // verus!
/// An array in a buffer of a plan's frame.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ArrayAt {
    /// The buffer.
    pub buffer: BufferIxWire,
    /// The array's first byte there: the same in every step, and where the launch's pointer is.
    pub offset: u64,
    /// The array.
    pub array: ProgramArrayWire,
}

/// The arrays that the buffers of a plan's frame hold. Whoever writes the plan writes this too; the
/// emitter holds each port against it and refuses one that does not fit. Every program that has an
/// array has it as the same one. No two share a byte.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct BufferArrays {
    /// Each array once.
    pub arrays: Vec<ArrayAt>,
}

/// An array as rows of `width` numbers: how many. A program reads its values so.
///
/// # Errors
/// What of the array does not fit.
pub fn as_rows(array: &ProgramArrayWire, width: u64) -> Result<u64, &'static str> {
    let total = crate::builder::count(&array.shape).ok_or("more elements than 64 bits count")?;
    if width == 0 || !total.is_multiple_of(width) {
        return Err("the array has no whole number of such rows");
    }
    let rows = total / width;
    let begins = |k: &usize| crate::builder::count(&array.shape[..*k]) == Some(rows);
    if (0..=array.shape.len()).any(|k| begins(&k)) {
        Ok(rows)
    } else {
        Err("no dimension of the array begins such a row")
    }
}

verus! {

// ---------------------------------------------------------------- What each chip has
/// These arrays, for what is said of a program.
// verus-lint: allow(no-new-open-spec): one view of the plan's data, which every proof about a border unfolds
pub open spec fn arrays_of(all: Seq<&ProgramArrayWire>) -> Seq<Array> {
    all.map_values(|a: &ProgramArrayWire| array_of(*a))
}

/// The arrays by their places in the list.
// verus-lint: allow(no-new-open-spec): one view of a list of places, which every proof about a border unfolds
pub open spec fn places_of(at: Seq<usize>) -> Seq<int> {
    at.map_values(|t: usize| t as int)
}

/// Which arrays of a list one chip has, by their places in it.
pub struct OwnPlaces {
    /// The places, ascending.
    pub at: Vec<usize>,
}

/// `places` are those of the arrays that each chip has.
#[verifier::opaque]
pub open spec fn places_on_all(arrays: Seq<Array>, chips: int, places: Seq<OwnPlaces>) -> bool {
    &&& places.len() == chips
    &&& forall|c: int|
        0 <= c < chips ==> places_of((#[trigger] places[c]).at@) == those_on(arrays, c)
}

/// `own` are the places of the arrays of a chip, and what it has of each.
#[verifier::opaque]
pub open spec fn owns(arrays: Seq<Array>, c: int, own: Seq<(usize, Type)>) -> bool {
    &&& own.len() == those_on(arrays, c).len()
    &&& forall|k: int|
        0 <= k < own.len() ==> (#[trigger] own[k]).0 == those_on(arrays, c)[k] && own[k].1.spec()
            == own_type(arrays[own[k].0 as int])
}

impl MeshShape {
    /// The arrays of `all` that chip `chip` has, by their places in the list, and what it has of
    /// each.
    ///
    /// # Errors
    /// A cut whose parts are not equal or do not fill the mesh.
    pub fn on_chip(self, chip: u64, all: &[&ProgramArrayWire]) -> (r: Result<
        Vec<(usize, Type)>,
        EmitError,
    >)
        ensures
            r matches Ok(own) ==> all_fit(arrays_of(all@), self.chips as int) && owns(
                arrays_of(all@),
                chip as int,
                own@,
            ),
    {
        let ghost arrays = arrays_of(all@);
        let ghost c = chip as int;
        let mut own: Vec<(usize, Type)> = Vec::new();
        let mut at: usize = 0;
        proof {
            reveal(owns);
        }
        while at < all.len()
            invariant
                at <= all@.len(),
                arrays == arrays_of(all@),
                c == chip,
                owns(arrays.take(at as int), c, own@),
                forall|t: int| 0 <= t < at ==> fits_mesh(#[trigger] arrays[t], self.chips as int),
            decreases all@.len() - at,
        {
            let array = all[at];
            let ghost a = arrays[at as int];
            let ghost before = own@;
            let mut shape = slice_to_vec(&array.shape);
            let mut here = true;
            match array.place {
                ProgramPlaceWire::Whole => {},
                ProgramPlaceWire::OnChip(c) => {
                    if c as u64 >= self.chips {
                        return refuse("array", "it lies on a chip that the mesh has not");
                    }
                    here = c as u64 == chip;
                },
                ProgramPlaceWire::Cut { axis, parts } => {
                    let (axis, parts) = (axis as usize, parts as u64);
                    let equal = parts > 0 && self.chips.is_multiple_of(parts) && axis < shape.len()
                        && shape[axis].is_multiple_of(parts);
                    if !equal {
                        return refuse("array", "a cut that gives the chips no equal parts");
                    }
                    let part = shape[axis] / parts;
                    shape.set(axis, part);
                },
            }
            proof {
                assert(a == array_of(*array));
                assert(arrays.take(at + 1).drop_last() =~= arrays.take(at as int));
                assert(arrays.take(at + 1).last() == a);
                assert(here == lies_on(a, c));
            }
            if here {
                let element = array.element;
                own.push((at, Type { element, shape }));
                proof {
                    assert(own@.last().1.spec() == own_type(a)) by {
                        assert(own@.last().1.spec().shape =~= own_type(a).shape);
                    }
                }
            }
            proof {
                assert(owns(arrays.take(at + 1), c, own@)) by {
                    reveal(owns);
                    lemma_those_on(arrays.take(at as int), c);
                    let next = arrays.take(at + 1);
                    assert forall|k: int| 0 <= k < own@.len() implies (#[trigger] own@[k]).0
                        == those_on(next, c)[k] && own@[k].1.spec() == own_type(
                        next[own@[k].0 as int],
                    ) by {
                        if k < before.len() {
                            assert(own@[k] == before[k]);
                            assert(before[k].0 == those_on(arrays.take(at as int), c)[k]);
                            assert(next[before[k].0 as int] == arrays.take(
                                at as int,
                            )[before[k].0 as int]);
                        }
                    }
                }
            }
            at += 1;
        }
        proof {
            assert(arrays.take(at as int) =~= arrays);
            reveal(all_fit);
        }
        Ok(own)
    }
}

/// What each chip has of some arrays: their places in the list, one list a chip, and their types,
/// which are the same on all.
type Shared = (Vec<OwnPlaces>, Vec<Type>);

/// Whether the plan's data can say how many chips there are.
///
/// # Errors
/// More than a `u32` counts.
pub(crate) fn chips_said(mesh: MeshShape) -> (r: Result<(), EmitError>)
    ensures
        r is Ok <==> mesh.chips <= u32::MAX,
{
    if mesh.chips > u32::MAX as u64 {
        return refuse("array", "a mesh of more chips than the plan's data can say");
    }
    Ok(())
}

/// What each chip has of `arrays`.
///
/// # Errors
/// As [`chips_said`] and [`MeshShape::on_chip`], and two chips that have arrays of other types.
pub(crate) fn shared(mesh: MeshShape, arrays: &[&ProgramArrayWire]) -> (r: Result<
    Shared,
    EmitError,
>)
    ensures
        r matches Ok((places, types)) ==> {
            &&& mesh.chips <= u32::MAX
            &&& all_fit(arrays_of(arrays@), mesh.chips as int)
            &&& types_on_all(arrays_of(arrays@), mesh.chips as int, specs(types@))
            &&& places_on_all(arrays_of(arrays@), mesh.chips as int, places@)
        },
{
    chips_said(mesh)?;
    let ghost all = arrays_of(arrays@);
    let (_, types) = parted(&mesh.on_chip(0, arrays)?);
    let mut places: Vec<OwnPlaces> = Vec::new();
    let mut chip: u64 = 0;
    while chip < mesh.chips
        invariant
            chip <= mesh.chips,
            all == arrays_of(arrays@),
            places@.len() == chip,
            forall|c: int| 0 <= c < chip ==> #[trigger] own_types_are(all, c, specs(types@)),
            forall|c: int|
                0 <= c < chip ==> places_of((#[trigger] places@[c]).at@) == those_on(all, c),
        decreases mesh.chips - chip,
    {
        let own = mesh.on_chip(chip, arrays)?;
        let (at, tys) = parted(&own);
        if !same_types(&tys, &types) {
            return refuse(
                "array",
                "two chips have arrays of other types, so no one text is for both",
            );
        }
        proof {
            reveal(owns);
            reveal(own_types_are);
            assert forall|v: int| 0 <= v < own@.len() implies places_of(at@)[v] == those_on(
                all,
                chip as int,
            )[v] by {
                assert(own@[v].0 == at@[v]);
            }
            assert(places_of(at@) =~= those_on(all, chip as int));
            assert forall|v: int| 0 <= v < tys@.len() implies own_type(
                all[those_on(all, chip as int)[v]],
            ) == #[trigger] specs(tys@)[v] by {
                assert(own@[v].0 == at@[v]);
                assert(own@[v].1.spec() == tys@[v].spec());
            }
            assert(own_types_are(all, chip as int, specs(types@)));
        }
        places.push(OwnPlaces { at });
        chip += 1;
    }
    proof {
        reveal(types_on_all);
        reveal(places_on_all);
    }
    Ok((places, types))
}

/// The places and the types, each as a list of its own.
fn parted(own: &[(usize, Type)]) -> (r: (Vec<usize>, Vec<Type>))
    ensures
        r.0@.len() == own@.len() && r.1@.len() == own@.len(),
        forall|k: int|
            0 <= k < own@.len() ==> (#[trigger] own@[k]).0 == r.0@[k] && own@[k].1.spec()
                == r.1@[k].spec(),
{
    let mut at: Vec<usize> = Vec::new();
    let mut tys: Vec<Type> = Vec::new();
    let mut k: usize = 0;
    while k < own.len()
        invariant
            k <= own@.len(),
            at@.len() == k && tys@.len() == k,
            forall|j: int|
                0 <= j < k ==> (#[trigger] own@[j]).0 == at@[j] && own@[j].1.spec()
                    == tys@[j].spec(),
        decreases own@.len() - k,
    {
        at.push(own[k].0);
        tys.push(copied(&own[k].1));
        k += 1;
    }
    (at, tys)
}

/// The arrays of the arguments.
pub(crate) fn taken(takes: &[ProgramTakesWire]) -> (r: Vec<&ProgramArrayWire>)
    ensures
        arrays_of(r@) == arrays_taken(takes@),
{
    let mut r: Vec<&ProgramArrayWire> = Vec::new();
    let mut t: usize = 0;
    while t < takes.len()
        invariant
            t <= takes@.len(),
            r@.len() == t,
            forall|k: int| 0 <= k < t ==> *(#[trigger] r@[k]) == takes@[k].array,
        decreases takes@.len() - t,
    {
        r.push(&takes[t].array);
        t += 1;
    }
    proof {
        assert(arrays_of(r@) =~= arrays_taken(takes@));
    }
    r
}

/// The arrays of the results.
pub(crate) fn given(gives: &[ProgramGivesWire]) -> (r: Vec<&ProgramArrayWire>)
    ensures
        arrays_of(r@) == arrays_given(gives@),
{
    let mut r: Vec<&ProgramArrayWire> = Vec::new();
    let mut g: usize = 0;
    while g < gives.len()
        invariant
            g <= gives@.len(),
            r@.len() == g,
            forall|k: int| 0 <= k < g ==> *(#[trigger] r@[k]) == gives@[k].array,
        decreases gives@.len() - g,
    {
        r.push(&gives[g].array);
        g += 1;
    }
    proof {
        assert(arrays_of(r@) =~= arrays_given(gives@));
    }
    r
}

/// On some chip value `v` is an argument that the program was given for good.
pub(crate) fn any_donated(
    takes: &[ProgramTakesWire],
    mesh: MeshShape,
    places: &[OwnPlaces],
    v: usize,
) -> bool
    requires
        places_on_all(arrays_taken(takes@), mesh.chips as int, places@),
        forall|c: int|
            0 <= c < mesh.chips ==> v < #[trigger] those_on(arrays_taken(takes@), c).len(),
{
    let mut c: usize = 0;
    while c < places.len()
        invariant
            places_on_all(arrays_taken(takes@), mesh.chips as int, places@),
            forall|c: int|
                0 <= c < mesh.chips ==> v < #[trigger] those_on(arrays_taken(takes@), c).len(),
        decreases places@.len() - c,
    {
        proof {
            reveal(places_on_all);
            let own = those_on(arrays_taken(takes@), c as int);
            lemma_those_on(arrays_taken(takes@), c as int);
            assert(places_of(places@[c as int].at@) == own);
            assert(places_of(places@[c as int].at@)[v as int] == own[v as int]);
        }
        if takes[places[c].at[v]].donated {
            return true;
        }
        c += 1;
    }
    false
}

// ---------------------------------------------------------------- The border
/// What a program takes and gives on one chip, the same on all.
pub(crate) struct Border {
    /// The type of each argument.
    pub(crate) inputs: Vec<Type>,
    /// The type of each result.
    pub(crate) outputs: Vec<Type>,
    /// For each result the argument whose memory it goes into, if it does.
    pub(crate) in_place: Vec<Option<usize>>,
}

/// The border of a program that takes and gives these arrays.
///
/// # Errors
/// As [`crate::builder::ModuleBuilder::finish`], but for the values.
pub(crate) fn border(mesh: MeshShape, takes: &[ProgramTakesWire], gives: &[ProgramGivesWire]) -> (r:
    Result<Border, EmitError>)
    ensures
        r matches Ok(b) ==> border_is(
            mesh.chips as int,
            takes@,
            gives@,
            specs(b.inputs@),
            specs(b.outputs@),
            b.in_place@,
        ),
{
    if mesh.chips == 0 {
        return refuse("array", "a mesh without a chip");
    }
    let (left, outputs) = shared(mesh, &given(gives))?;
    let (own, inputs) = shared(mesh, &taken(takes))?;
    given_back(takes, gives)?;
    proof {
        reveal(places_on_all);
    }
    let in_place = places_in(takes, gives, &own[0].at, &left[0].at, Ghost(0));
    let mut c: usize = 0;
    while c < left.len()
        invariant
            c <= left@.len(),
            left@.len() == mesh.chips && own@.len() == mesh.chips,
            places_on_all(arrays_taken(takes@), mesh.chips as int, own@),
            places_on_all(arrays_given(gives@), mesh.chips as int, left@),
            gives_back(takes@, gives@),
            forall|k: int| 0 <= k < c ==> #[trigger] all_go_into(takes@, gives@, k, in_place@),
        decreases left@.len() - c,
    {
        proof {
            reveal(places_on_all);
        }
        let here = places_in(takes, gives, &own[c].at, &left[c].at, Ghost(c as int));
        if !same_places(&here, &in_place) {
            return refuse("outputs", "the chips give their inputs back in another order");
        }
        c += 1;
    }
    proof {
        reveal(border_is);
    }
    Ok(Border { inputs, outputs, in_place })
}

/// What was given for good, and that alone, is given back.
fn given_back(takes: &[ProgramTakesWire], gives: &[ProgramGivesWire]) -> (r: Result<(), EmitError>)
    ensures
        r is Ok ==> gives_back(takes@, gives@),
{
    if !apart(gives) {
        return refuse("outputs", "two values go to one place");
    }
    let mut g: usize = 0;
    while g < gives.len()
        invariant
            g <= gives@.len(),
            forall|k: int| 0 <= k < g ==> #[trigger] goes_back(takes@, gives@, k),
        decreases gives@.len() - g,
    {
        if let ProgramResultWire::InPlace(t) = gives[g].into {
            let array = &gives[g].array;
            if is_float(array.element) {
                return refuse(
                    "outputs",
                    "an array of floats goes into an input's memory: bits that nobody wrote may change",
                );
            }
            let t = t as usize;
            if t >= takes.len() || !takes[t].donated || !same_array(&takes[t].array, array) {
                return refuse("outputs", "the input is another array, or not given for good");
            }
        }
        g += 1;
    }
    let mut t: usize = 0;
    while t < takes.len()
        invariant
            t <= takes@.len(),
            forall|k: int| 0 <= k < t && takes@[k].donated ==> #[trigger] comes_back(gives@, k),
        decreases takes@.len() - t,
    {
        if takes[t].donated && (t > u32::MAX as usize || !goes_to(
            gives,
            gives.len(),
            ProgramResultWire::InPlace(t as u32),
        )) {
            return refuse("outputs", "an input that was given for good is not given back");
        }
        proof {
            if takes@[t as int].donated {
                lemma_comes_back(gives@, t as u32);
            }
        }
        t += 1;
    }
    proof {
        reveal(gives_back);
    }
    Ok(())
}

/// A result of the plan's data that goes into argument `t` is one that brings it back.
proof fn lemma_comes_back(gives: Seq<ProgramGivesWire>, t: u32)
    requires
        exists|g: int|
            0 <= g < gives.len() && (#[trigger] gives[g]).into == ProgramResultWire::InPlace(t),
    ensures
        comes_back(gives, t as int),
{
    reveal(comes_back);
    let g = choose|g: int|
        0 <= g < gives.len() && (#[trigger] gives[g]).into == ProgramResultWire::InPlace(t);
    assert(result_place(gives[g].into) == ResultPlace::InPlace(t as int));
}

/// No two results go to one place.
fn apart(gives: &[ProgramGivesWire]) -> (r: bool)
    ensures
        r ==> go_apart(gives@),
{
    let mut g: usize = 0;
    while g < gives.len()
        invariant
            g <= gives@.len(),
            forall|k: int, h: int|
                0 <= k < h < g ==> (#[trigger] gives@[k]).into != (#[trigger] gives@[h]).into,
        decreases gives@.len() - g,
    {
        if goes_to(gives, g, gives[g].into) {
            return false;
        }
        g += 1;
    }
    proof {
        reveal(go_apart);
    }
    true
}

/// One of the first `n` results goes to this place.
fn goes_to(gives: &[ProgramGivesWire], n: usize, into: ProgramResultWire) -> (r: bool)
    requires
        n <= gives@.len(),
    ensures
        r == exists|g: int| 0 <= g < n && (#[trigger] gives@[g]).into == into,
{
    let mut g: usize = 0;
    while g < n
        invariant
            g <= n <= gives@.len(),
            forall|k: int| 0 <= k < g ==> (#[trigger] gives@[k]).into != into,
        decreases n - g,
    {
        let same = match (gives[g].into, into) {
            (ProgramResultWire::InPlace(a), ProgramResultWire::InPlace(b)) => a == b,
            (ProgramResultWire::Fresh(a), ProgramResultWire::Fresh(b)) => a == b,
            _ => false,
        };
        if same {
            return true;
        }
        g += 1;
    }
    false
}

/// The two arrays are one.
fn same_array(a: &ProgramArrayWire, b: &ProgramArrayWire) -> (r: bool)
    ensures
        r == (array_of(*a) == array_of(*b)),
{
    let place = match (a.place, b.place) {
        (ProgramPlaceWire::OnChip(c), ProgramPlaceWire::OnChip(d)) => c == d,
        (ProgramPlaceWire::Whole, ProgramPlaceWire::Whole) => true,
        (
            ProgramPlaceWire::Cut { axis, parts },
            ProgramPlaceWire::Cut { axis: other, parts: many },
        ) => axis == other && parts == many,
        _ => false,
    };
    place && same_element(a.element, b.element) && same_shape(&a.shape, &b.shape)
}

/// For each result of chip `c` the argument whose memory it goes into: `own` are the chip's
/// arguments, `left` its results.
fn places_in(
    takes: &[ProgramTakesWire],
    gives: &[ProgramGivesWire],
    own: &[usize],
    left: &[usize],
    Ghost(c): Ghost<int>,
) -> (r: Vec<Option<usize>>)
    requires
        places_of(own@) == those_on(arrays_taken(takes@), c),
        places_of(left@) == those_on(arrays_given(gives@), c),
        gives_back(takes@, gives@),
    ensures
        all_go_into(takes@, gives@, c, r@),
{
    let mut r: Vec<Option<usize>> = Vec::new();
    while r.len() < left.len()
        invariant
            r@.len() <= left@.len(),
            places_of(own@) == those_on(arrays_taken(takes@), c),
            places_of(left@) == those_on(arrays_given(gives@), c),
            gives_back(takes@, gives@),
            forall|o: int| 0 <= o < r@.len() ==> goes_into(takes@, gives@, c, o, #[trigger] r@[o]),
        decreases left@.len() - r@.len(),
    {
        let o = r.len();
        proof {
            lemma_given_back_there(takes@, gives@, c, o as int);
            assert(places_of(left@)[o as int] == left@[o as int]);
        }
        let at = match gives[left[o]].into {
            ProgramResultWire::Fresh(_) => None,
            ProgramResultWire::InPlace(t) => {
                let i = place_in(own, t as usize);
                assert(places_of(own@)[i as int] == t);
                Some(i)
            },
        };
        r.push(at);
    }
    proof {
        reveal(all_go_into);
    }
    r
}

/// Where argument `t` stands among a chip's own.
proof fn lemma_place_of(own: Seq<usize>, t: usize) -> (k: int)
    requires
        places_of(own).contains(t as int),
    ensures
        0 <= k < own.len() && own[k] == t,
{
    let k = choose|k: int| 0 <= k < own.len() && places_of(own)[k] == t;
    assert(places_of(own)[k] == own[k]);
    k
}

/// The number that argument `t` has on a chip whose arguments are `own`, among which it is.
fn place_in(own: &[usize], t: usize) -> (r: usize)
    requires
        places_of(own@).contains(t as int),
    ensures
        r < own@.len() && own@[r as int] == t,
{
    let ghost k = lemma_place_of(own@, t);
    let mut i: usize = 0;
    while own[i] != t
        invariant
            i <= k < own@.len(),
            own@[k] == t,
        decreases k - i,
    {
        i += 1;
    }
    i
}

/// The two lists are one.
fn same_places(a: &[Option<usize>], b: &[Option<usize>]) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a@.len() - i,
    {
        let same = match (a[i], b[i]) {
            (Some(x), Some(y)) => x == y,
            (None, None) => true,
            _ => false,
        };
        if !same {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

} // verus!
