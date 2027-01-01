//! **A port that reads some numbers of an array that the program takes whole**
//! (`check_some_of`): the matrices of the experts, of which a routed node reads those of the
//! routed ones, and a node of the shared expert one of the last ones. The program multiplies with
//! the whole array, so a value behind the port's that is no number would leave its result unknown,
//! where the contract has one. Therefore the port is taken only if **the unit's ports together read
//! all of the array**: an item that has its inputs has numbers for every port, and so for every
//! place of it.
use super::super::asked::{Asked, No};
use super::super::origin::{ArgumentNumbers, Origin, Steps};
#[cfg(verus_keep_ghost)]
use super::super::{
    asked::array_at,
    origin::is_placed,
    places::{in_order_of, lemma_in_order},
    unit::{SeenAs, ValueSeen},
};
use super::bounded::{bounds_of_bytes, check_bounded};
use super::*;
use crate::compose::dense::{stands, Stands, Starts};
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::{flat, inside, unflat, volume, HloIndex, HloValue};
#[cfg(verus_keep_ghost)]
use crate::meaning::RunStart;
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, exact_rows::some_of};

verus! {

/// The `n` numbers of `m` from number `first` on, as an array of their own.
pub(crate) open spec fn run_in(m: HloMeaning, first: int, n: u64) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: Ty { element: m(w).ty.element, shape: seq![n] },
            at: |c: int, i: HloIndex| (m(w).at)(c, unflat(m(w).ty.shape, first + i[0])),
        }
}

/// The first `upto` numbers of `z` are known on the chip, to every item of the unit.
#[verifier::opaque]
spec fn known_upto(
    program: Program,
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    (z, chip): (HloMeaning, int),
    upto: int,
) -> bool {
    forall|u: Lowered, r: ProgramLaunch, i: int, k: int|
        is_held(u, program, c, codecs) && u.happened(r) && #[trigger] u.item(r, i) && 0 <= k < upto
            ==> is_known(
            z(u.start(r)).ty.element,
            #[trigger] (z(u.start(r)).at)(chip, unflat(z(u.start(r)).ty.shape, k)),
        )
}

/// An index of one dimension.
proof fn lemma_one_index(n: u64, k: int)
    requires
        0 <= k < n,
    ensures
        volume(seq![n]) == n && unflat(seq![n], k) == seq![k],
{
    let s = seq![n];
    reveal_with_fuel(volume, 2);
    reveal_with_fuel(unflat, 2);
    assert(s.drop_last() =~= Seq::<u64>::empty());
    vstd::arithmetic::div_mod::lemma_small_mod(k as nat, n as nat);
    assert(unflat(s, k) =~= seq![k]);
}

/// **A run of an array that stands in a row stands in a row**, that much later.
proof fn lemma_run_placed(
    program: Program,
    (z, chip): (HloMeaning, int),
    (at, next): (ArgumentNumbers, ArgumentNumbers),
    (first, n): (u64, u64),
)
    requires
        is_placed(program, z, chip, at) && in_order_of(at.shape@, at.strides@),
        first + n <= volume(at.shape@),
        next.take == at.take && next.element == at.element && next.kept == at.kept,
        next.shape@ == seq![n] && next.strides@ == seq![1u64],
        next.origin == at.origin + first,
    ensures
        is_placed(program, run_in(z, first as int, n), chip, next),
        in_order_of(next.shape@, next.strides@),
{
    let run = run_in(z, first as int, n);
    let (was, now) = (|i: HloIndex| at.place(i), |i: HloIndex| next.place(i));
    reveal(is_placed);
    assert forall|u: Lowered, a: crate::proofs::array_places::ArrayIn|
        u.p == program && #[trigger] next.is_in(u, a) implies numbers_of(
        run,
        u,
        next.read(a),
        chip,
        next.shape@,
        now,
    ) by {
        assert(at.is_in(u, a) && at.read(a) == next.read(a));
        assert(numbers_of(z, u, at.read(a), chip, at.shape@, was));
        reveal(numbers_of);
        assert forall|r: ProgramLaunch| #![trigger u.start(r)] u.happened(r) implies run(
            u.start(r),
        ).ty == (Ty { element: next.element, shape: next.shape@ }) && forall|i: HloIndex|
         #[trigger]
            inside(next.shape@, i) ==> (run(u.start(r)).at)(chip, i) == number_in(
                next.read(a),
                u,
                r,
                now(i),
            ) by {
            let w = u.start(r);
            assert(z(w).ty == (Ty { element: at.element, shape: at.shape@ }));
            assert forall|i: HloIndex| #[trigger] inside(next.shape@, i) implies (run(w).at)(
                chip,
                i,
            ) == number_in(next.read(a), u, r, now(i)) by {
                reveal(inside);
                assert(0 <= i[0] < n);
                let j = unflat(at.shape@, first + i[0]);
                lemma_index_of(at.shape@, first + i[0]);
                lemma_in_order(at.origin as int, at.shape@, at.strides@, j);
                assert(was(j) == at.origin + first + i[0]);
                assert(now(i) == next.origin + i[0]) by {
                    assert(i =~= seq![i[0]]);
                    assert(i.drop_last() =~= Seq::<int>::empty());
                    assert(next.strides@.drop_last() =~= Seq::<u64>::empty());
                    reveal_with_fuel(super::super::origin::strided, 2);
                }
            }
        }
    }
    assert(in_order_of(next.shape@, next.strides@)) by {
        reveal_with_fuel(super::super::places::step_of, 1);
    }
}

/// The run of the array that begins at number `first`, `n` long.
fn run_from(at: &ArgumentNumbers, first: u64, n: u64) -> (r: Option<ArgumentNumbers>)
    ensures
        r matches Some(next) ==> {
            &&& next.take == at.take && next.element == at.element && next.kept == at.kept
            &&& next.shape@ == seq![n] && next.strides@ == seq![1u64]
            &&& next.origin == at.origin + first
        },
{
    let origin = at.origin.checked_add(first)?;
    let (mut shape, mut strides): (Vec<u64>, Vec<u64>) = (Vec::new(), Vec::new());
    shape.push(n);
    strides.push(1);
    proof {
        assert(shape@ =~= seq![n]);
        assert(strides@ =~= seq![1u64]);
    }
    Some(
        ArgumentNumbers {
            take: at.take,
            element: at.element,
            kept: at.kept,
            shape,
            strides,
            origin,
        },
    )
}

/// Where a port reads a run that all items share: its first number, and how many. `None` for a port
/// of another array, of another kind, or of a format that is neither the element's own nor one of
/// bytes with bounds.
fn shared_run(asked: Asked<'_>, (at, to): (&ArgumentNumbers, (BufferIxWire, i64)), q: usize) -> (r:
    Option<(u64, u64)>)
    requires
        q < asked.contract.inputs@.len(),
    ensures
        r matches Some(run) ==> {
            let port = asked.contract.inputs@[q as int];
            let v = read_view(port.view);
            &&& reads_view(read_port(port), v) && v.cells.len() == 1
            &&& v.cells[0].buffer == BufferId(to.0.0 as nat) && v.cells[0].dtype.width == width(
                at.element,
            )
            &&& reads_columns(
                v,
                Columns { width: 0, row: 0, first: run.0, count: run.1 },
                true,
                to.1 as int,
            )
        },
{
    let port = &asked.contract.inputs[q];
    let view = &port.view;
    if !is_plain_port(port) || view.cells.len() != 1 || view.cells[0].buffer.0 != to.0.0 {
        return None;
    }
    if view.cells[0].width != bytes(at.element) || !(has_format(asked, view, at.element)
        || bounds_of_bytes(asked, view).is_some()) {
        return None;
    }
    proof {
        lemma_one_cell_read(*view);
    }
    match stands(view, &asked.contract.items.linear, Starts { array: to.1, table: 0 }) {
        Ok(Stands::Shared { first, count }) => Some((first, count)),
        _ => None,
    }
}

/// Whether port `q` reads run `first`, `n` long, of the value, whose numbers are `at`.
fn reads_run(
    asked: Asked<'_>,
    (at, to): (&ArgumentNumbers, (BufferIxWire, i64)),
    q: usize,
    (first, n): (u64, u64),
    seen: Ghost<SeenBy>,
) -> (r: Result<(), No>)
    requires
        q < asked.contract.inputs@.len(),
        in_order_of(at.shape@, at.strides@) && first + n <= volume(at.shape@),
        asked.right() && seen@.0 ==> {
            &&& is_placed(seen@.1, seen@.3, seen@.2, *at)
            &&& forall|u: Lowered| #[trigger]
                is_held(u, seen@.1, *asked.contract, asked.codecs@) ==> at.is_in(
                    u,
                    array_at(to.0, to.1, at.kept),
                )
        },
    ensures
        asked.right() && seen@.0 && r is Ok ==> port_right(
            seen@.1,
            *asked.contract,
            asked.codecs@,
            (q as int, seen@.2),
            OperandMeaning::Flat(run_in(seen@.3, first as int, n)),
        ),
{
    let other = "other numbers of the array than the port's";
    let port = &asked.contract.inputs[q];
    let own = has_format(asked, &port.view, at.element);
    if !own && bounds_of_bytes(asked, &port.view).is_none() {
        return Err(
            "a port of a format that is neither the array's own nor one of bytes with bounds",
        );
    }
    let Some(has) = shared_run(asked, (at, to), q) else {
        return Err(other);
    };
    let Some(next) = run_from(at, first, n) else {
        return Err(other);
    };
    if has.1 != n || has.0 != next.origin {
        return Err(other);
    }
    let ghost z = run_in(seen@.3, first as int, n);
    proof {
        if asked.right() && seen@.0 {
            lemma_run_placed(seen@.1, (seen@.3, seen@.2), (*at, next), (first, n));
        }
    }
    let seen: Ghost<SeenBy> = Ghost((seen@.0, seen@.1, seen@.2, z));
    if own {
        check_flat(asked, (port, q), (&next, to), has, seen)
    } else {
        check_bounded(asked, (port, q), (&next, to), has, seen)
    }
}

/// What a run that a port reads makes known.
proof fn lemma_more_known(
    program: Program,
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    (z, chip): (HloMeaning, int),
    q: int,
    (first, n): (u64, u64),
)
    requires
        known_upto(program, c, codecs, (z, chip), first as int),
        port_right(program, c, codecs, (q, chip), OperandMeaning::Flat(run_in(z, first as int, n))),
    ensures
        known_upto(program, c, codecs, (z, chip), first + n),
{
    let run = run_in(z, first as int, n);
    reveal(known_upto);
    assert forall|u: Lowered, r: ProgramLaunch, i: int, k: int|
        is_held(u, program, c, codecs) && u.happened(r) && #[trigger] u.item(r, i) && 0 <= k < first
            + n implies is_known(
        z(u.start(r)).ty.element,
        #[trigger] (z(u.start(r)).at)(chip, unflat(z(u.start(r)).ty.shape, k)),
    ) by {
        if k >= first {
            let w = u.start(r);
            reveal(port_right);
            assert(port_is(u, q, chip, OperandMeaning::Flat(run)));
            reveal(port_is);
            assert(is_flat(run(w), chip)) by {
                reveal(tensor_of);
                reveal(tensors_at);
            }
            reveal(is_flat);
            lemma_one_index(n, k - first);
            assert(is_known(
                run(w).ty.element,
                (run(w).at)(chip, unflat(run(w).ty.shape, k - first)),
            ));
        }
    }
}

/// **With all of the array known, those numbers of it are what the port reads.**
proof fn lemma_some_right(
    program: Program,
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    (z, chip): (HloMeaning, int),
    p: int,
    (first, n): (u64, u64),
    shape: Seq<u64>,
)
    requires
        known_upto(program, c, codecs, (z, chip), volume(shape)) && 0 <= volume(shape),
        port_right(program, c, codecs, (p, chip), OperandMeaning::Flat(run_in(z, first as int, n))),
        forall|u: Lowered, r: ProgramLaunch|
            is_held(u, program, c, codecs) && #[trigger] u.happened(r) ==> z(u.start(r)).ty.shape
                == shape,
    ensures
        port_right(
            program,
            c,
            codecs,
            (p, chip),
            OperandMeaning::Flat(some_of(z, first as nat, n as nat)),
        ),
{
    reveal(tensors_at);
    let (run, x) = (run_in(z, first as int, n), some_of(z, first as nat, n as nat));
    reveal(port_right);
    assert forall|u: Lowered| #[trigger] is_held(u, program, c, codecs) implies port_is(
        u,
        p,
        chip,
        OperandMeaning::Flat(x),
    ) by {
        assert(port_is(u, p, chip, OperandMeaning::Flat(run)));
        reveal(port_is);
        assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
            let ts = tensors_at(OperandMeaning::Flat(x), u.start(r), chip, i);
            ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
        } by {
            let w = u.start(r);
            assert(is_flat(z(w), chip)) by {
                reveal(is_flat);
                reveal(known_upto);
                assert(z(w).ty.shape == shape);
            }
            // Of a known array both are the same numbers at the same places.
            assert(x(w).ty == run(w).ty);
            assert forall|k: int| 0 <= k < n implies (#[trigger] (x(w).at)(
                chip,
                unflat(seq![n], k),
            )) == (run(w).at)(chip, unflat(seq![n], k)) by {
                lemma_one_index(n, k);
            }
            assert(is_flat(run(w), chip)) by {
                reveal(tensor_of);
            }
            assert(volume(seq![n]) == n) by {
                reveal_with_fuel(volume, 2);
                assert(seq![n].drop_last() =~= Seq::<u64>::empty());
            }
            assert(is_flat(x(w), chip)) by {
                reveal(is_flat);
            }
            assert(flat_of(x(w), chip) =~= flat_of(run(w), chip)) by {
                reveal(flat_of);
            }
            reveal(tensor_of);
        }
    }
}

/// The value has the array's shape, in every run.
proof fn lemma_placed_shape(
    program: Program,
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    (z, chip): (HloMeaning, int),
    (at, a): (ArgumentNumbers, ArrayIn),
)
    requires
        is_placed(program, z, chip, at),
        forall|u: Lowered| #[trigger] is_held(u, program, c, codecs) ==> at.is_in(u, a),
    ensures
        forall|u: Lowered, r: ProgramLaunch|
            is_held(u, program, c, codecs) && #[trigger] u.happened(r) ==> z(u.start(r)).ty.shape
                == at.shape@,
{
    reveal(is_placed);
    reveal(numbers_of);
    assert forall|u: Lowered, r: ProgramLaunch|
        is_held(u, program, c, codecs) && #[trigger] u.happened(r) implies z(u.start(r)).ty.shape
        == at.shape@ by {
        assert(at.is_in(u, a));
        assert(numbers_of(z, u, at.read(a), chip, at.shape@, |i: HloIndex| at.place(i)));
    }
}

/// **Whether port `p` reads the `n` numbers of `x` from number `first` on**, an array that the
/// program takes whole, and the unit's ports read all of it.
pub(crate) fn check_some_of(
    asked: Asked<'_>,
    steps: &Steps<'_>,
    (p, chip): (usize, u64),
    (x, first, n): (Val, u64, u64),
) -> (r: Result<(), No>)
    requires
        p < asked.contract.inputs@.len(),
    ensures
        asked.right() && steps.right() && r is Ok ==> port_right(
            steps.it().program(),
            *asked.contract,
            asked.codecs@,
            (p as int, chip as int),
            OperandMeaning::Flat(some_of((steps.values().m)(x), first as nat, n as nat)),
        ),
{
    let of = match steps.numbers_seen(x, chip, None) {
        Ok(Origin::Placed(of)) => of,
        Ok(_) => return Err("rows that numbers name, taken as one array"),
        Err(why) => return Err(why),
    };
    let to = match begins(asked, steps, &of) {
        Ok(to) => to,
        Err(why) => return Err(why),
    };
    let Some(all) = of.count() else {
        return Err("an array of more numbers than 64 bits count");
    };
    if !of.in_a_row() || n > all || first > all - n {
        return Err("other numbers of the array than the port's");
    }
    let ghost z = (steps.values().m)(x);
    let ghost (program, c, codecs) = (steps.it().program(), *asked.contract, asked.codecs@);
    let ghost seen: SeenBy = (steps.right(), program, chip as int, z);
    proof {
        if steps.right() {
            assert((ValueSeen { value: x, bits_of: None, of: SeenAs::Itself }).meaning(
                steps.values(),
            ) == z);
        }
    }
    reads_run(asked, (&of, to), p, (first, n), Ghost(seen))?;
    let mut upto = 0;
    proof {
        if asked.right() && steps.right() {
            assert(known_upto(program, c, codecs, (z, chip as int), 0)) by {
                reveal(known_upto);
            }
        }
    }
    while upto < all
        invariant
            upto <= all && all == volume(of.shape@) && in_order_of(of.shape@, of.strides@),
            z == (steps.values().m)(x) && c == *asked.contract && codecs == asked.codecs@,
            seen == (steps.right(), program, chip as int, z),
            asked.right() && seen.0 ==> {
                &&& is_placed(program, z, chip as int, of)
                &&& forall|u: Lowered| #[trigger]
                    is_held(u, program, c, codecs) ==> of.is_in(u, array_at(to.0, to.1, of.kept))
                &&& known_upto(program, c, codecs, (z, chip as int), upto as int)
            },
        decreases all - upto,
    {
        let next = match next_run(asked, (&of, to), upto) {
            Some(next) => next,
            None => {
                return Err(
                    "an array of which no port of the unit reads some part: one value there that is no number would leave the whole result unknown",
                );
            },
        };
        if next.1 > all - upto {
            return Err("other numbers of the array than the port's");
        }
        reads_run(asked, (&of, to), next.0, (upto, next.1), Ghost(seen))?;
        proof {
            if asked.right() && seen.0 {
                lemma_more_known(
                    program,
                    c,
                    codecs,
                    (z, chip as int),
                    next.0 as int,
                    (upto, next.1),
                );
            }
        }
        upto += next.1;
    }
    proof {
        if asked.right() && steps.right() {
            lemma_placed_shape(
                program,
                c,
                codecs,
                (z, chip as int),
                (of, array_at(to.0, to.1, of.kept)),
            );
            lemma_some_right(program, c, codecs, (z, chip as int), p as int, (first, n), of.shape@);
        }
    }
    Ok(())
}

/// The port that goes on at number `upto` of the array, and how many it reads: not none.
fn next_run(asked: Asked<'_>, (at, to): (&ArgumentNumbers, (BufferIxWire, i64)), upto: u64) -> (r:
    Option<(usize, u64)>)
    ensures
        r matches Some(next) ==> next.0 < asked.contract.inputs@.len() && next.1 > 0,
{
    let from = at.origin.checked_add(upto)?;
    let mut q: usize = 0;
    while q < asked.contract.inputs.len()
        invariant
            q <= asked.contract.inputs@.len(),
        decreases asked.contract.inputs@.len() - q,
    {
        if let Some((first, count)) = shared_run(asked, (at, to), q) {
            if first == from && count > 0 {
                return Some((q, count));
            }
        }
        q += 1;
    }
    None
}

} // verus!
