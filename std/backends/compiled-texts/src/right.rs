//! **A program whose text meets its unit's contract is right for the unit's event**
//! (`theorem_program_right`): what the backend believes of each declared program (`program_right`)
//! follows from what the emitter proves of the text (`meets_unit`) and from one sentence about the
//! compiler and the chips (`file_keeps_meaning`). That one is taken as a premise here, and proved
//! from what is believed of the text's lines in [`crate::program_lines`].
//!
//! The two sides speak of one run in other words. The compiler's sentence has the bytes that each
//! chip was given and gave; the statement has a launch over memory. Here a run of the first kind is
//! shown to be one of the second (`lemma_ran`).
//!
//! **What the backend can take from `meets_unit`** is its byte half alone: no byte changed that the
//! event may not write, and the event's facts about whole numbers hold after. The half about exact
//! numbers is never a fact about a chip, since a chip rounds.
//!
//! That both begin with the same is `lemma_one_start` of the emitter's proofs.
//!
//! Beside the two there are two conditions, by name:
//! - `one_border`: each value lies whole on chips that there are, and each chip has as many of them
//!   as the text says. A finished module gives such a program (`lemma_module_program`).
//! - `new_named_whole` (the emitter's): the event may write every byte of a new result.
//!   `meets_unit` does not say it: a run that leaves such a byte as it was keeps to the event, and
//!   the backend, which lays the whole array over what was there, asks that the byte is named.
#[cfg(verus_keep_ghost)]
use crate::launch::*;
#[cfg(verus_keep_ghost)]
use crate::program::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::{any_args, program_right, receives};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::ir::{Module, Ty, Val};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::meaning::{
    believed::*, border::*, num::*, ops::*, unit::*, RunStart, RunsOwn,
};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::proofs::array_places::{lemma_index_of, lemma_place_of};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::proofs::bytes::new_named_whole;
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::proofs::module::*;
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::proofs::starts::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::{
    lemma_said_the_same, one_array, said_by, text_says, theorem_one_text_one_data,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One run in both words
/// What each chip has, as the compiler's sentence speaks of it: the bytes alone.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn holds_of(lists: Seq<ChipLists>) -> Seq<ChipHolds> {
    lists.map_values(
        |on: ChipLists|
            ChipHolds {
                arrays: on.arrays.map_values(|a: ChipBytes| ArrayBytes { bytes: a.bytes }),
            },
    )
}

/// The runs that the backend knows of a file, in the words of the compiler's sentence.
// verus-lint: allow(bytes): a file is named by its digest
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
#[verifier::opaque]
pub open spec fn gave(file_ran: spec_fn(Seq<u8>, RanLists) -> bool) -> spec_fn(
    Seq<u8>,
    Seq<ChipHolds>,
    Seq<ChipHolds>,
) -> bool {
    |file: Seq<u8>, takes: Seq<ChipHolds>, gives: Seq<ChipHolds>|
        exists|ran: RanLists| #[trigger]
            file_ran(file, ran) && takes == holds_of(ran.takes) && gives == holds_of(ran.gives)
}

// ---------------------------------------------------------------- What is asked of the program
/// The array lies whole on one of `chips` chips, or on each.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn lies_whole(a: Array, chips: int) -> bool {
    match a.place {
        ChipPlace::On(c) => 0 <= c < chips,
        ChipPlace::Everywhere => true,
        ChipPlace::Parts(..) => false,
    }
}

/// **Every chip runs one text**: there are chips, each value lies whole on some, and each chip
/// takes arrays of the same types and has as many results as the text gives.
#[verifier::opaque]
pub open spec fn one_border(p: Program) -> bool {
    let taken = taken_arrays(p);
    let given = given_arrays(p);
    &&& p.chips > 0
    &&& forall|t: int| 0 <= t < taken.len() ==> lies_whole(#[trigger] taken[t], p.chips as int)
    &&& forall|g: int| 0 <= g < given.len() ==> lies_whole(#[trigger] given[g], p.chips as int)
    &&& forall|c: int| 0 <= c < p.chips ==> #[trigger] own_types_are(taken, c, kinds_taken(p))
    &&& forall|c: int| 0 <= c < p.chips ==> (#[trigger] those_on(given, c)).len() == p.outputs.len()
}

// ---------------------------------------------------------------- Which array is a chip's which
/// Each port is the array at its place.
#[verifier::opaque]
spec fn ports_are(ports: Seq<ProgramPort>, arrays: Seq<Array>, chips: int) -> bool {
    &&& ports.len() == arrays.len()
    &&& forall|t: int| 0 <= t < ports.len() ==> is_array(#[trigger] ports[t], arrays[t], chips)
}

/// Among the first `n` arrays the backend counts a chip's own as the statement does.
proof fn lemma_counted(ports: Seq<ProgramPort>, arrays: Seq<Array>, chips: int, c: int, n: int)
    requires
        ports_are(ports, arrays, chips),
        0 <= c < chips,
        0 <= n <= arrays.len(),
    ensures
        those_on(arrays.take(n), c).len() == place_on(ports, c, n),
        forall|t: int|
            0 <= t < n && lies_on(#[trigger] arrays[t], c) ==> 0 <= place_on(ports, c, t)
                < place_on(ports, c, n) && those_on(arrays.take(n), c)[place_on(ports, c, t)] == t,
    decreases n,
{
    if n > 0 {
        lemma_counted(ports, arrays, chips, c, n - 1);
        let front = arrays.take(n - 1);
        assert(arrays.take(n).drop_last() =~= front);
        assert(arrays.take(n).last() == arrays[n - 1]);
        assert(ports[n - 1].chips.contains(c) <==> lies_on(arrays[n - 1], c)) by {
            reveal(ports_are);
            assert(is_array(ports[n - 1], arrays[n - 1], chips));
            reveal(is_array);
        }
        assert forall|t: int| 0 <= t < n && lies_on(#[trigger] arrays[t], c) implies 0 <= place_on(
            ports,
            c,
            t,
        ) < place_on(ports, c, n) && those_on(arrays.take(n), c)[place_on(ports, c, t)] == t by {
            if t < n - 1 {
                assert(those_on(front, c)[place_on(ports, c, t)] == t);
            }
        }
    } else {
        assert(arrays.take(0) =~= Seq::empty());
    }
}

/// The place of an array among a chip's own, and the array of a place.
proof fn lemma_whose_place(ports: Seq<ProgramPort>, arrays: Seq<Array>, chips: int, c: int)
    requires
        ports_are(ports, arrays, chips),
        0 <= c < chips,
    ensures
        those_on(arrays, c).len() == place_on(ports, c, ports.len() as int),
        forall|t: int|
            0 <= t < arrays.len() && lies_on(#[trigger] arrays[t], c) ==> 0 <= place_on(ports, c, t)
                < those_on(arrays, c).len() && those_on(arrays, c)[place_on(ports, c, t)] == t,
        forall|v: int|
            0 <= v < those_on(arrays, c).len() ==> {
                let t = #[trigger] those_on(arrays, c)[v];
                0 <= t < arrays.len() && lies_on(arrays[t], c) && place_on(ports, c, t) == v
            },
{
    assert(ports.len() == arrays.len()) by {
        reveal(ports_are);
    }
    lemma_counted(ports, arrays, chips, c, arrays.len() as int);
    assert(arrays.take(arrays.len() as int) =~= arrays);
    lemma_those_on(arrays, c);
    let own = those_on(arrays, c);
    assert forall|v: int| 0 <= v < own.len() implies {
        let t = #[trigger] own[v];
        0 <= t < arrays.len() && lies_on(arrays[t], c) && place_on(ports, c, t) == v
    } by {
        let t = own[v];
        let u = place_on(ports, c, t);
        assert(lies_on(arrays[t], c));
        assert(own[u] == t);
        if u < v {
            assert(own[u] < own[v]);
        } else if v < u {
            assert(own[v] < own[u]);
        }
    }
}

/// Chip `c` has, as its array `v`, the bytes of the value that the list names there.
proof fn lemma_dealt_bytes(
    ports: Seq<ProgramPort>,
    arrays: Seq<Array>,
    chips: int,
    vals: Seq<Laid>,
    lists: Seq<ChipLists>,
    c: int,
    v: int,
)
    requires
        ports_are(ports, arrays, chips),
        dealt(ports, chips, vals, lists),
        0 <= c < chips,
        0 <= v < those_on(arrays, c).len(),
    ensures
        0 <= those_on(arrays, c)[v] < arrays.len(),
        lies_on(arrays[those_on(arrays, c)[v]], c),
        lists.len() == chips,
        holds_of(lists)[c].arrays[v].bytes == vals[those_on(arrays, c)[v]].bytes,
{
    lemma_whose_place(ports, arrays, chips, c);
    assert(ports.len() == arrays.len()) by {
        reveal(ports_are);
    }
    let t = those_on(arrays, c)[v];
    assert(lies_on(arrays[t], c) && place_on(ports, c, t) == v);
    assert(ports[t].chips.contains(c)) by {
        reveal(ports_are);
        assert(is_array(ports[t], arrays[t], chips));
        reveal(is_array);
    }
    reveal(dealt);
    assert(lists[c].arrays[place_on(ports, c, t)].bytes == vals[t].bytes);
}

// ---------------------------------------------------------------- Bytes in memory
/// An element of a value that lies in memory has the value's bytes.
proof fn lemma_element_there(m: Mem, a: Laid, ty: Ty, x: int)
    requires
        mem_has(m, a),
        laid_whole(a),
        a.at.len == volume(ty.shape) * width(ty.element),
        0 <= x < volume(ty.shape),
    ensures
        element_bytes(m, a.at.addr(), ty.element, x) == Some(bytes_at(a.bytes, ty.element, x)),
{
    let (w, n, at) = (width(ty.element) as int, volume(ty.shape), a.at.addr());
    lemma_mul_nonnegative(x, w);
    lemma_mul_inequality(x + 1, n, w);
    lemma_mul_is_distributive_add_other_way(w, x, 1);
    assert((x + 1) * w == x * w + w);
    let first = addr_plus(at, x * w);
    assert forall|j: int| 0 <= j < w implies {
        let y = #[trigger] addr_plus(first, j);
        m.bytes.contains_key(y) && m.bytes[y] == a.bytes[x * w + j]
    } by {
        reveal(mem_has);
        assert(covers(a, addr_plus(first, j)));
    }
    assert(read_bytes(m, first, w as nat)->0 =~= bytes_at(a.bytes, ty.element, x));
}

/// The memory after the run has each result, since no two results share a byte.
proof fn lemma_given_there(before: Seq<Laid>, gives: Seq<Laid>, g: int)
    requires
        0 <= g < gives.len(),
        forall|r: int, r2: int|
            0 <= r < r2 < gives.len() ==> apart(#[trigger] gives[r], #[trigger] gives[r2]),
    ensures
        mem_has(mem_of(before + gives), gives[g]),
{
    reveal(mem_has);
    lemma_lay_all(before, gives);
    assert forall|x: Addr| #[trigger] covers(gives[g], x) implies mem_of(
        before + gives,
    ).bytes.contains_key(x) && mem_of(before + gives).bytes[x] == byte_at(gives[g], x) by {
        assert forall|j: int| g < j < gives.len() implies !covers(#[trigger] gives[j], x) by {
            assert(apart(gives[g], gives[j]));
        }
        lemma_newest_is(gives, x, g);
        assert(ranges(gives).contains(x));
    }
}

// ---------------------------------------------------------------- One launch in both words
/// What is given of one launch: it is the backend's, over the arrays that were laid, of a program
/// that both sides mean, and the event's facts hold where it starts.
#[verifier::opaque]
spec fn one_launch_of(d: ProgramData, p: Program, k: KernelContract, made: MadeLaunch) -> bool {
    &&& one_program(d, p) && one_border(p) && one_launch(k)
    &&& receives(k.events[0], made.args, made.on)
    &&& lies_right(d, made.on, made.note, made.ran)
    &&& made.on.m == mem_of(made.laid)
}

/// The ports of both lists are the program's arrays, and what the launch took and gave was dealt to
/// the chips by them.
proof fn lemma_ports(d: ProgramData, p: Program, k: KernelContract, made: MadeLaunch)
    requires
        one_launch_of(d, p, k, made),
    ensures
        ports_are(d.takes, taken_arrays(p), p.chips as int),
        ports_are(d.gives, given_arrays(p), p.chips as int),
        dealt(d.takes, p.chips as int, made.note.takes, made.ran.takes),
        dealt(d.gives, p.chips as int, made.note.gives, made.ran.gives),
{
    reveal(one_launch_of);
    reveal(lies_right);
    reveal(same_arrays);
    reveal(ports_are);
    assert forall|t: int| 0 <= t < d.takes.len() implies is_array(
        #[trigger] d.takes[t],
        taken_arrays(p)[t],
        p.chips as int,
    ) by {
        assert(taken_arrays(p)[t] == p.takes[t].array);
    }
    assert forall|g: int| 0 <= g < d.gives.len() implies is_array(
        #[trigger] d.gives[g],
        given_arrays(p)[g],
        p.chips as int,
    ) by {
        assert(given_arrays(p)[g] == p.gives[g].array);
    }
}

/// Element `i` of input `v` of chip `c`: what the chip was given there is what the memory has.
proof fn lemma_input(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    made: MadeLaunch,
    of: (int, int, HloIndex),
)
    requires
        one_launch_of(d, p, k, made),
        0 <= of.1 < kinds_taken(p).len(),
        has_place(p.chips, kinds_taken(p)[of.1].shape, of.0, of.2),
    ensures
        given_there(
            p,
            (launch_of(k), made.args, made.on.m),
            holds_of(made.ran.takes),
            of.0,
            of.1,
            of.2,
        ),
{
    let (c, v, i) = of;
    let (arrays, kind, chips) = (taken_arrays(p), kinds_taken(p)[v], p.chips as int);
    lemma_ports(d, p, k, made);
    reveal(one_launch_of);
    reveal(one_border);
    assert(own_types_are(arrays, c, kinds_taken(p)));
    reveal(own_types_are);
    lemma_dealt_bytes(d.takes, arrays, chips, made.note.takes, made.ran.takes, c, v);
    let t = those_on(arrays, c)[v];
    let (a, val) = (arrays[t], made.note.takes[t]);
    assert(own_type(a) == kind);
    assert(lies_whole(a, chips) && a == p.takes[t].array);
    assert(own_type(a) == a.ty && whole_index(a, chips, c, i) == i);
    lemma_place_of(kind.shape, i);
    lemma_taken(d, p, k, made, t);
    assert(mem_has(made.on.m, val) && laid_whole(val) && val.at.len == volume(a.ty.shape) * width(
        a.ty.element,
    )) by {
        reveal(lies_right);
        reveal(one_memory);
        assert(at_pointer(made.on.sent, made.on.dev, d.takes[t], val));
        assert(as_long(d.takes[t], p.takes[t].array.ty));
    }
    lemma_element_there(made.on.m, val, a.ty, flat(a.ty.shape, i));
}

/// **Each chip was given the memory's bytes**, so the run began where the statement's does.
proof fn lemma_given_so(d: ProgramData, p: Program, k: KernelContract, made: MadeLaunch)
    requires
        one_launch_of(d, p, k, made),
    ensures
        chips_given(p, (launch_of(k), made.args, made.on.m), holds_of(made.ran.takes)),
{
    let (at, takes) = ((launch_of(k), made.args, made.on.m), holds_of(made.ran.takes));
    let kinds = kinds_taken(p);
    assert forall|c: int, v: int, i: HloIndex|
        0 <= v < kinds.len() && has_place(
            p.chips,
            kinds[v].shape,
            c,
            i,
        ) implies #[trigger] given_there(p, at, takes, c, v, i) by {
        lemma_input(d, p, k, made, (c, v, i));
    }
    assert forall|c: int| 0 <= c < p.chips implies #[trigger] own_types_are(
        taken_arrays(p),
        c,
        kinds,
    ) by {
        reveal(one_launch_of);
        reveal(one_border);
    }
    reveal(chips_given);
}

/// Element `x` of result `g` is what some chip left there.
proof fn lemma_left(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    made: MadeLaunch,
    rd: ByteReading,
    (g, x): (int, int),
    own: RunsOwn,
) -> (by: (int, int, HloIndex))
    requires
        one_launch_of(d, p, k, made),
        forall|c: int, v: int|
            0 <= c < p.chips && 0 <= v < those_on(given_arrays(p), c).len()
                ==> #[trigger] output_kept(
                p,
                rd,
                given_world(p, rd, holds_of(made.ran.takes), own),
                holds_of(made.ran.gives),
                c,
                v,
            ),
        0 <= g < p.gives.len(),
        0 <= x < volume(p.gives[g].array.ty.shape),
    ensures
        left_by(
            p,
            world(p, rd, launch_of(k), made.args, made.on.m, false, own),
            rd,
            g,
            x,
            bytes_at(made.note.gives[g].bytes, p.gives[g].array.ty.element, x),
            by,
        ),
{
    let w = world(p, rd, launch_of(k), made.args, made.on.m, false, own);
    let w2 = given_world(p, rd, holds_of(made.ran.takes), own);
    let (arrays, chips, a) = (given_arrays(p), p.chips as int, p.gives[g].array);
    lemma_ports(d, p, k, made);
    lemma_given_so(d, p, k, made);
    lemma_one_start(p, rd, (launch_of(k), made.args, made.on.m), holds_of(made.ran.takes), own);
    assert(w == w2);
    assert(arrays[g] == a);
    assert(chips > 0 && lies_whole(arrays[g], chips) && forall|c: int|
        0 <= c < p.chips ==> (#[trigger] those_on(arrays, c)).len() == p.outputs.len()) by {
        reveal(one_launch_of);
        reveal(one_border);
    }
    let c = match a.place {
        ChipPlace::On(c) => c,
        _ => 0,
    };
    lemma_whose_place(d.gives, arrays, chips, c);
    assert(lies_on(arrays[g], c));
    let v = place_on(d.gives, c, g);
    let i = unflat(a.ty.shape, x);
    assert(those_on(arrays, c)[v] == g);
    lemma_index_of(a.ty.shape, x);
    lemma_dealt_bytes(d.gives, arrays, chips, made.note.gives, made.ran.gives, c, v);
    assert(output_kept(p, rd, w2, holds_of(made.ran.gives), c, v));
    assert(own_type(a) == a.ty && whole_index(a, chips, c, i) == i);
    assert(holds_element(
        rd,
        a.ty.element,
        (p.outputs[v](w2).at)(c, i),
        bytes_at(made.note.gives[g].bytes, a.ty.element, x),
    )) by {
        reveal(output_kept);
    }
    reveal(left_by);
    (c, v, i)
}

/// The bytes that the results lie over are those of the values that were laid.
proof fn lemma_given_ranges(d: ProgramData, p: Program, k: KernelContract, made: MadeLaunch)
    requires
        one_launch_of(d, p, k, made),
    ensures
        given_bytes(p, launch_of(k), made.args, made.on.m) == ranges(made.note.gives),
        made.note.gives.len() == p.gives.len(),
{
    reveal(one_launch_of);
    let (l, args, m, gives) = (launch_of(k), made.args, made.on.m, made.note.gives);
    assert(gives.len() == p.gives.len()) by {
        reveal(lies_right);
        reveal(dealt);
        reveal(one_memory);
    }
    assert forall|x: Addr| #[trigger]
        given_bytes(p, l, args, m).contains(x) <==> ranges(gives).contains(x) by {
        reveal(given_bytes);
        lemma_newest(gives, x);
        if given_bytes(p, l, args, m).contains(x) {
            let g = choose|g: int|
                0 <= g < p.gives.len() && (#[trigger] given_at(p, l, args, m, g)) is Some
                    && array_bytes(given_at(p, l, args, m, g)->0, p.gives[g].array.ty).contains(x);
            lemma_given(d, p, k, made, g);
            assert(covers(gives[g], x));
        }
        if let Some(g) = newest(gives, x) {
            lemma_given(d, p, k, made, g);
            assert(given_at(p, l, args, m, g) is Some);
        }
    }
    assert(given_bytes(p, l, args, m) =~= ranges(gives));
}

/// **A run that the compiler's sentence speaks of is one of the statement's**, over the memory that
/// the backend keeps.
proof fn lemma_ran(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    made: MadeLaunch,
    rd: ByteReading,
    own: RunsOwn,
)
    requires
        one_launch_of(d, p, k, made),
        is_own(own),
        forall|c: int, v: int|
            0 <= c < p.chips && 0 <= v < those_on(given_arrays(p), c).len()
                ==> #[trigger] output_kept(
                p,
                rd,
                given_world(p, rd, holds_of(made.ran.takes), own),
                holds_of(made.ran.gives),
                c,
                v,
            ),
    ensures
        ran(
            p,
            rd,
            launch_of(k),
            made.args,
            made.on.m,
            mem_of(run_of_launch(d, made.laid, made.note).after()),
            false,
        ),
{
    let (l, args, m0, note) = (launch_of(k), made.args, made.on.m, made.note);
    let run = run_of_launch(d, made.laid, note);
    let m1 = mem_of(run.after());
    let w = world(p, rd, l, args, m0, false, own);
    assert(one_program(d, p) && lies_right(d, made.on, note, made.ran) && m0 == mem_of(made.laid)
        && receives(k.events[0], args, made.on)) by {
        reveal(one_launch_of);
    }
    assert(d.in_place.len() == d.gives.len()) by {
        reveal(one_memory);
    }
    lemma_launch_hands_over(d, made.laid, made.on, note, made.ran);
    lemma_given_ranges(d, p, k, made);
    lemma_lay_all(run.before, note.gives);
    assert(same_outside(m0, m1, given_bytes(p, l, args, m0)));
    assert forall|g: int, x: int|
        #![trigger element_bytes(m1, given_at(p, l, args, m0, g)->0, p.gives[g].array.ty.element, x)]
        0 <= g < p.gives.len() && 0 <= x < volume(p.gives[g].array.ty.shape) implies {
        let bytes = element_bytes(
            m1,
            given_at(p, l, args, m0, g)->0,
            p.gives[g].array.ty.element,
            x,
        );
        bytes is Some && exists|by: (int, int, HloIndex)| #[trigger]
            left_by(p, w, rd, g, x, bytes->0, by)
    } by {
        let ty = p.gives[g].array.ty;
        lemma_given(d, p, k, made, g);
        assert(mem_has(m1, note.gives[g]) && laid_whole(note.gives[g]) && note.gives[g].at.len
            == volume(ty.shape) * width(ty.element)) by {
            reveal(lies_right);
            reveal(one_memory);
            assert(as_long(d.gives[g], ty));
            assert(at_pointer(made.on.sent, made.on.dev, d.gives[g], note.gives[g]));
            lemma_given_there(run.before, note.gives, g);
        }
        lemma_element_there(m1, note.gives[g], ty, x);
        let by = lemma_left(d, p, k, made, rd, (g, x), own);
        let bytes = element_bytes(m1, given_at(p, l, args, m0, g)->0, ty.element, x);
        assert(bytes == Some(bytes_at(note.gives[g].bytes, ty.element, x)));
        assert(left_by(p, w, rd, g, x, bytes->0, by));
    }
    assert(ran_by(p, rd, l, args, (m0, m1), false, own)) by {
        reveal(ran_by);
    }
    reveal(ran);
}

// ---------------------------------------------------------------- What the backend asks
/// Each result kept to what the event may write, if the run did.
proof fn lemma_results_keep(d: ProgramData, p: Program, k: KernelContract, made: MadeLaunch, r: int)
    requires
        one_launch_of(d, p, k, made),
        launched(p, k, made.args, made.on.m),
        new_named_whole(p, k),
        0 <= r < p.gives.len(),
        ({
            let writes = views_write_bytes(made.on.m, made.args, k.events[0].writes);
            let given = given_bytes(p, launch_of(k), made.args, made.on.m);
            same_outside(
                made.on.m,
                mem_of(run_of_launch(d, made.laid, made.note).after()),
                given.intersect(writes),
            )
        }),
    ensures
        result_keeps(
            run_of_launch(d, made.laid, made.note).before,
            run_of_launch(d, made.laid, made.note).gives[r],
            views_write_bytes(made.on.m, made.args, k.events[0].writes),
        ),
{
    let (note, m0) = (made.note, made.on.m);
    let run = run_of_launch(d, made.laid, note);
    let m1 = mem_of(run.after());
    let writes = views_write_bytes(m0, made.args, k.events[0].writes);
    let given = given_bytes(p, launch_of(k), made.args, m0);
    lemma_given_ranges(d, p, k, made);
    reveal(one_launch_of);
    reveal(one_memory);
    lemma_launch_hands_over(d, made.laid, made.on, note, made.ran);
    lemma_given(d, p, k, made, r);
    assert(as_long(d.gives[r], p.gives[r].array.ty));
    assert(run.gives[r].array == note.gives[r]);
    reveal(result_keeps);
    match p.gives[r].into {
        ResultPlace::Fresh(_) => {
            reveal(new_named_whole);
            assert(run.gives[r].from == ResultFrom::Fresh);
            let _ = given_at(p, launch_of(k), made.args, m0, r);
        },
        ResultPlace::InPlace(t) => {
            let val = note.takes[t];
            assert(run.gives[r].from == ResultFrom::InPlace(made.laid.len() + t));
            assert(mem_has(m0, val) && note.gives[r].at == val.at && note.takes.len()
                == d.takes.len()) by {
                reveal(lies_right);
                reveal(dealt);
                assert(d.in_place[r] == Some(t));
                let _ = d.takes[t];
            }
            assert(run.before[made.laid.len() + t] == val);
            assert(mem_has(m1, note.gives[r])) by {
                reveal(lies_right);
                lemma_given_there(run.before, note.gives, r);
            }
            reveal(mem_has);
            assert forall|x: Addr| #[trigger]
                covers(note.gives[r], x) && !writes.contains(x) implies byte_at(note.gives[r], x)
                == byte_at(val, x) by {
                assert(covers(val, x));
                assert(given.intersect(writes).complement().contains(x));
            }
        },
    }
}

/// **A program is right for its event**, if its text meets the contract of which that is the event,
/// and the compiler and the chips keep what the text means. It is right for any arguments, so for
/// those that a plan allows (`lemma_right_for_fewer`).
pub proof fn theorem_program_right(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    sem: Sem,
    rd: ByteReading,
    ops: Seq<RegisteredSpecWire>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        meets_unit(p, k, sem, rd, ops),
        file_keeps_meaning(p, rd, d.file, gave(file_ran)),
        one_program(d, p),
        one_border(p),
        new_named_whole(p, k),
    ensures
        program_right(d, k.events[0], any_args(), file_ran),
{
    let e = k.events[0];
    assert(one_launch(k) && bytes_right(p, k, rd)) by {
        reveal(meets_unit);
    }
    assert forall|run: RanLists, args: Args, laid: Seq<Laid>, on: LaunchAt, l: LaunchNote|
        file_ran(d.file, run) && on.m == mem_of(laid) && #[trigger] receives(e, args, on)
            && #[trigger] lies_right(d, on, l, run) implies #[trigger] program_ok(
        e,
        args,
        run_of_launch(d, laid, l),
    ) by {
        let made = MadeLaunch { args, on, note: l, ran: run, laid };
        theorem_one_launch(d, p, k, rd, file_ran, made);
    }
    reveal(program_right);
}

/// **A launch at whose start the event's facts held keeps the frame of the contract**: the run is
/// an execution of the event that keeps to it, and each copy is exact.
pub(crate) proof fn theorem_launch_meets(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    rd: ByteReading,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    made: MadeLaunch,
)
    requires
        one_launch(k),
        bytes_right(p, k, rd),
        file_keeps_meaning(p, rd, d.file, gave(file_ran)),
        one_program(d, p),
        one_border(p),
        file_ran(d.file, made.ran),
        made.on.m == mem_of(made.laid),
        receives(k.events[0], made.args, made.on),
        lies_right(d, made.on, made.note, made.ran),
        ints_hold(k.events[0].int_pre, made.on.m, made.args),
    ensures
        meets_frame(
            k,
            rd.codecs,
            unit_of(
                p,
                k,
                made.args,
                made.on.m,
                mem_of(run_of_launch(d, made.laid, made.note).after()),
                IMap::empty(),
            ),
        ),
{
    let (args, m0) = (made.args, made.on.m);
    let m1 = mem_of(run_of_launch(d, made.laid, made.note).after());
    assert(one_launch_of(d, p, k, made)) by {
        reveal(one_launch_of);
    }
    theorem_asked_where_launched(d, p, k, made);
    assert(d.in_place.len() == d.gives.len()) by {
        reveal(one_memory);
    }
    lemma_launch_hands_over(d, made.laid, made.on, made.note, made.ran);
    let (takes, gives) = (holds_of(made.ran.takes), holds_of(made.ran.gives));
    assert(gave(file_ran)(d.file, takes, gives)) by {
        reveal(gave);
    }
    reveal(file_keeps_meaning);
    let own = choose|own: RunsOwn| #[trigger]
        is_own(own) && forall|c: int, v: int|
            0 <= c < p.chips && 0 <= v < those_on(given_arrays(p), c).len()
                ==> #[trigger] output_kept(p, rd, given_world(p, rd, takes, own), gives, c, v);
    lemma_ran(d, p, k, made, rd, own);
    reveal(bytes_right);
}

/// The same of one launch: the run of the file kept to the event.
pub(crate) proof fn theorem_one_launch(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    rd: ByteReading,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    made: MadeLaunch,
)
    requires
        one_launch(k),
        bytes_right(p, k, rd),
        file_keeps_meaning(p, rd, d.file, gave(file_ran)),
        one_program(d, p),
        one_border(p),
        new_named_whole(p, k),
        file_ran(d.file, made.ran),
        made.on.m == mem_of(made.laid),
        receives(k.events[0], made.args, made.on),
        lies_right(d, made.on, made.note, made.ran),
    ensures
        program_ok(k.events[0], made.args, run_of_launch(d, made.laid, made.note)),
{
    let (e, args, m0) = (k.events[0], made.args, made.on.m);
    let run = run_of_launch(d, made.laid, made.note);
    let m1 = mem_of(run.after());
    assert(one_launch_of(d, p, k, made)) by {
        reveal(one_launch_of);
    }
    theorem_asked_where_launched(d, p, k, made);
    assert(d.in_place.len() == d.gives.len()) by {
        reveal(one_memory);
    }
    lemma_launch_hands_over(d, made.laid, made.on, made.note, made.ran);
    if ints_hold(e.int_pre, m0, args) {
        theorem_launch_meets(d, p, k, rd, file_ran, made);
        let ev = unit_of(p, k, args, m0, m1, IMap::empty());
        assert(event_ok(k.events[0], ev.args, ev.events[0])) by {
            reveal(meets_frame);
        }
        assert forall|r: int| 0 <= r < run.gives.len() implies result_keeps(
            run.before,
            #[trigger] run.gives[r],
            views_write_bytes(m0, args, e.writes),
        ) by {
            lemma_given_ranges(d, p, k, made);
            lemma_results_keep(d, p, k, made, r);
        }
    }
    reveal(program_ok);
}

// ---------------------------------------------------------------- Of a finished module
/// Each array of a finished module is that of the start's data, if one text says the data of both.
proof fn lemma_same_data(wire: ProgramWire, own: ProgramWire, module: Module)
    requires
        module.has_data(own),
        said_by(wire) == said_by(own),
    ensures
        forall|t: int|
            0 <= t < wire.takes@.len() ==> #[trigger] module.program().takes[t].array == array_of(
                wire.takes@[t].array,
            ),
        forall|g: int|
            0 <= g < wire.gives@.len() ==> #[trigger] module.program().gives[g].array == array_of(
                wire.gives@[g].array,
            ),
{
    let p = module.program();
    lemma_said_the_same(wire, own);
    assert forall|t: int| 0 <= t < wire.takes@.len() implies #[trigger] p.takes[t].array
        == array_of(wire.takes@[t].array) by {
        assert(one_array(wire.takes@[t].array, own.takes@[t].array));
    }
    assert forall|g: int| 0 <= g < wire.gives@.len() implies #[trigger] p.gives[g].array
        == array_of(wire.gives@[g].array) by {
        assert(one_array(wire.gives@[g].array, own.gives@[g].array));
    }
}

/// A finished module whose values lie whole has one border on all chips.
proof fn lemma_one_border(wire: ProgramWire, file: Seq<u8>, module: Module)
    requires
        module.right(),
        ported(wire),
        one_program(data_of(wire, file), module.program()),
        forall|t: int|
            0 <= t < wire.takes@.len() ==> #[trigger] module.program().takes[t].array == array_of(
                wire.takes@[t].array,
            ),
        forall|g: int|
            0 <= g < wire.gives@.len() ==> #[trigger] module.program().gives[g].array == array_of(
                wire.gives@[g].array,
            ),
    ensures
        one_border(module.program()),
{
    let p = module.program();
    let w: RunStart = arbitrary();
    let (taken, given, chips) = (taken_arrays(p), given_arrays(p), p.chips as int);
    let (ins, outs) = (
        specs(module.inputs@),
        module.outputs@.map_values(|v: Val| module.m(v)(w).ty),
    );
    reveal(one_memory);
    assert(taken =~= arrays_taken(module.takes@));
    assert(given =~= arrays_given(module.gives@));
    assert(0 < chips && all_fit(taken, chips) && all_fit(given, chips) && types_on_all(
        taken,
        chips,
        ins,
    ) && types_on_all(given, chips, outs)) by {
        reveal(Module::right);
        assert(module.right_in(w));
        reveal(Module::right_in);
        reveal(border_is);
    }
    assert(ins =~= kinds_taken(p)) by {
        reveal(types_on_all);
        assert(own_types_are(taken, 0, ins));
        reveal(own_types_are);
    }
    assert forall|t: int| 0 <= t < taken.len() implies lies_whole(#[trigger] taken[t], chips) by {
        reveal(all_fit);
        reveal(ported);
        assert(p.takes[t].array == array_of(wire.takes@[t].array));
        assert(fits_mesh(taken[t], chips));
    }
    assert forall|g: int| 0 <= g < given.len() implies lies_whole(#[trigger] given[g], chips) by {
        reveal(all_fit);
        reveal(ported);
        assert(p.gives[g].array == array_of(wire.gives@[g].array));
        assert(fits_mesh(given[g], chips));
    }
    assert forall|c: int| 0 <= c < p.chips implies #[trigger] own_types_are(
        taken,
        c,
        kinds_taken(p),
    ) by {
        reveal(types_on_all);
    }
    assert forall|c: int| 0 <= c < p.chips implies (#[trigger] those_on(given, c)).len()
        == p.outputs.len() by {
        reveal(types_on_all);
        assert(own_types_are(given, c, outs));
        reveal(own_types_are);
    }
    reveal(one_border);
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// Both sides mean one program by a text whose first lines say the data of both, and each chip runs
/// the whole of it.
pub(crate) proof fn lemma_module_program(
    text: Seq<u8>,
    wire: ProgramWire,
    file: Seq<u8>,
    module: Module,
)
    requires
        module.right(),
        ported(wire),
        text_says(text, wire),
        module.says(text),
    ensures
        one_program(data_of(wire, file), module.program()),
        one_border(module.program()),
{
    reveal(Module::says);
    let own = choose|own: ProgramWire| #[trigger] module.has_data(own) && text_says(text, own);
    theorem_one_text_one_data(text, wire, own);
    lemma_one_program(wire, own, file, module);
    lemma_same_data(wire, own, module);
    lemma_one_border(wire, file, module);
}

} // verus!
