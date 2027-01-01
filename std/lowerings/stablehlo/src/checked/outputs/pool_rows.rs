//! **A store of keys or of values holds its nodes' rows**: an output whose view reads one half of
//! each row at the row's slot of the pool. Where the store is, and that the view names just that
//! half, is found with the pool (`PoolStore` and what `proofs/stored.rs` asks of it); that what was
//! stored is the node's row is shown as of every other output (`has_node`).
use super::*;
use crate::checked::pool::{check_half, find_pool, PoolSeen};
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::checked::pool::{
    comes_as_given,
    itself::lemma_storing_note,
    numbers_left, pool_left, store_is,
    view::{is_half, is_of, lemma_names_rows},
};
#[cfg(verus_keep_ghost)]
use crate::checked::note::all_hold;
#[cfg(verus_keep_ghost)]
use crate::checked::unit::kernels_keep;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    member_list::reads_back,
    store::{is_pool, rows_for},
    stored::*,
};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

verus! {

/// What the store puts in this half of each position: the keys (0) or the values (1).
pub(crate) open spec fn half_kept(s: PoolStore, half: int) -> HloMeaning {
    if half == 0 {
        s.kept.keys
    } else {
        s.kept.values
    }
}

/// Item `i`'s row of what is stored has the bits of the node's row.
proof fn lemma_row_kept(
    u: Lowered,
    s: PoolStore,
    half: int,
    (r, i, j): (ProgramLaunch, int, int),
    want: Tensor,
)
    requires
        store_is(u.p, u.k, s),
        want == row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i),
        has_row_there(
            u,
            (r, i, j),
            half_kept(s, half),
            s.chip,
            (s.at.t.element, s.at.format),
            s.at.long(),
        ),
    ensures
        want.len() == s.at.long(),
        row_bits(
            u.start(r),
            half_kept(s, half)(u.start(r)),
            s.chip,
            i,
            (s.at.t.element, s.at.format),
            want,
        ),
{
    reveal(has_row_there);
    assert(float_format(s.at.format)) by {
        reveal(store_is);
        reveal(store_lies);
        reveal(StoredRows::typed);
    }
    let (w, given, of) = (
        u.start(r),
        half_kept(s, half)(u.start(r)),
        (s.at.t.element, s.at.format),
    );
    reveal(row_bits);
    assert forall|e: int| 0 <= e < want.len() implies rebitten(
        w.decode,
        #[trigger] cell(given, s.chip, i, e),
        of.0,
        of.1,
    ) == HloNum::Real(want[e]) by {
        assert(stands_for(w.decode, cell(given, s.chip, i, e), of, want[e]));
    }
}

/// What is found of such an output: it reads one half of the store, and what is stored there is its
/// node's value.
pub(crate) open spec fn is_kept_there(u: Lowered, s: PoolStore, half: int, o: int, j: nat) -> bool {
    &&& u.rd.codecs == u.sem.codecs && store_is(u.p, u.k, s) && leaves_rows(u.p, u.rd, u.k, s)
    &&& 0 <= half < 2
    &&& names_rows(u.rd, u.k.outputs[o].view, s.at, half)
    &&& u.k.outputs[o].source == Operand::Body(j) && j < u.k.body.len()
    &&& has_node(
        u,
        j as int,
        half_kept(s, half),
        s.chip,
        (s.at.t.element, s.at.format),
        s.at.long(),
    )
}

/// Item `i`'s row of the node is what the output holds.
proof fn lemma_kept_holds(
    u: Lowered,
    s: PoolStore,
    half: int,
    (o, j): (int, nat),
    (r, i): (ProgramLaunch, int),
)
    requires
        is_kept_there(u, s, half, o, j) && is_asked(u, r, i, j as int, s.chip),
        is_row((u.nodes[j as int].m)(u.start(r)), u.nodes[j as int].chip, i),
    ensures
        u.output_holds(r, i, o),
{
    let want = row_of((u.nodes[j as int].m)(u.start(r)), u.nodes[j as int].chip, i);
    assert(has_row_there(
        u,
        (r, i, j as int),
        half_kept(s, half),
        s.chip,
        (s.at.t.element, s.at.format),
        s.at.long(),
    )) by {
        reveal(has_node);
    }
    lemma_row_kept(u, s, half, (r, i, j as int), want);
    lemma_node_wanted(u, r, i, o, j);
    reveal(store_is);
    lemma_pool_output(u, r, s, half, o, i, want);
}

/// **An output that reads one half of the store owes nothing**; and it tells what the node has.
pub(crate) proof fn lemma_store_owes_nothing(u: Lowered, s: PoolStore, half: int, o: int, j: nat)
    requires
        is_kept_there(u, s, half, o, j) && has_it_too(u, j as int, s.chip),
        0 <= s.chip < u.p.chips,
    ensures
        u.output_owed(o) && u.output_tells(o),
{
    assert(u.output_owed(o)) by {
        reveal(Lowered::output_owed);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.request_known(
                r,
                i,
                nodes_up_to(u.k.outputs[o].source),
            ) implies #[trigger] u.output_holds(r, i, o) by {
            reveal(nodes_up_to);
            lemma_known_is_asked(u, r, i, j as int, s.chip);
            lemma_kept_holds(u, s, half, (o, j), (r, i));
        }
    }
    reveal(Lowered::output_tells);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.row_on_all(
            r,
            i,
            j as int,
        ) implies #[trigger] u.output_holds(r, i, o) by {
        lemma_all_are_asked(u, r, i, j as int, s.chip);
        lemma_kept_holds(u, s, half, (o, j), (r, i));
    }
}

/// What the note of the pool says of the types: the keys and the values are rows, as long as a half
/// of a position, of the pool's integers or, where a pinned kernel stores them, of its numbers.
proof fn lemma_stored_types(notes: Seq<LoweringNote>, f: ModuleValues, n: int)
    requires
        all_hold(notes, f),
        0 <= n < notes.len(),
    ensures
        match notes[n] {
            LoweringNote::Stored { rows, keys, values, value, .. } => {
                let t = f.ty(value);
                &&& f.ty(keys) == rows_for(t, rows) && f.ty(values) == rows_for(t, rows)
                &&& 0 <= t.shape[3] * t.shape[4] <= u64::MAX
            },
            LoweringNote::StoredAndAttended { .. } | LoweringNote::StoredWindowed(_) => {
                let v = notes[n].storing_vals();
                let t = f.ty(v.left);
                &&& f.ty(v.keys).shape.len() == 2 && f.ty(v.values).shape.len() == 2
                &&& f.ty(v.keys).shape[1] == t.shape[3] * t.shape[4]
                &&& f.ty(v.values).shape[1] == t.shape[3] * t.shape[4]
            },
            _ => true,
        },
{
    reveal(all_hold);
    reveal(LoweringNote::holds);
    reveal(is_pool);
    assert(notes[n].holds(f));
    match notes[n] {
        LoweringNote::Stored { value, .. } => {
            let t = f.ty(value);
            vstd::arithmetic::mul::lemma_mul_nonnegative(t.shape[3] as int, t.shape[4] as int);
        },
        LoweringNote::StoredAndAttended { .. } | LoweringNote::StoredWindowed(_) => {
            lemma_storing_note(notes[n], f);
        },
        _ => {},
    }
}

/// **The node's row is what the kernel left of it**: the kernel was given the node's own numbers,
/// and what came back holds them.
proof fn lemma_left_has_node(
    u: Lowered,
    s: PoolStore,
    (half, j): (int, int),
    given: (HloMeaning, HloMeaning),
    note: LoweringNote,
)
    requires
        numbers_left(u.p, u.k, s, given, note) && note.asks(u.rd) && 0 <= half < 2,
        s.at.t.element is U16 && s.at.format is Bf16,
        has_node(
            u,
            j,
            if half == 0 {
                given.0
            } else {
                given.1
            },
            s.chip,
            (Element::Bf16, Element::Bf16),
            s.at.long(),
        ),
    ensures
        has_node(u, j, half_kept(s, half), s.chip, (s.at.t.element, s.at.format), s.at.long()),
{
    let from = if half == 0 {
        given.0
    } else {
        given.1
    };
    let (of, long) = ((s.at.t.element, s.at.format), s.at.long());
    assert forall|r: ProgramLaunch, i: int| #[trigger]
        is_asked(u, r, i, j, s.chip) implies has_row_there(
        u,
        (r, i, j),
        half_kept(s, half),
        s.chip,
        of,
        long,
    ) by {
        let w = u.start(r);
        let want = row_of((u.nodes[j].m)(w), u.nodes[j].chip, i);
        assert(has_row_there(u, (r, i, j), from, s.chip, (Element::Bf16, Element::Bf16), long)) by {
            reveal(has_node);
        }
        reveal(has_row_there);
        reveal(rebitten);
        assert(launched(u.p, u.k, r.args, r.m0)) by {
            reveal(Lowered::happened);
        }
        let run = (r.args, r.m0, true, r.own);
        assert(comes_as_given((u.p, u.rd, u.k), s, given, run, (half, i))) by {
            reveal(numbers_left);
        }
        reveal(reads_back);
        assert forall|e: int| 0 <= e < long implies stands_for(
            w.decode,
            #[trigger] cell(half_kept(s, half)(w), s.chip, i, e),
            of,
            want[e],
        ) by {
            assert(stands_for(
                w.decode,
                cell(from(w), s.chip, i, e),
                (Element::Bf16, Element::Bf16),
                want[e],
            ));
            assert(cell(from(w), s.chip, i, e) == HloNum::Real(want[e]));
        }
    }
    reveal(has_node);
}

/// [`find_pool`] for the result that `left` is: what the store there is, by its number.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn pool_there(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
    g: Ghost<int>,
) -> (r: Result<PoolSeen, No>)
    requires
        of.1.right() && of.1.it() == *of.0 && all_hold(of.2@, of.1.values()),
        asked.right(),
        is_left(*of.0, of.1.kept_types(), read_launch(*asked.launch), g@, *left),
    ensures
        r matches Ok(seen) ==> {
            let (p, k, f) = (of.0.program(), read_contract(*asked.contract), of.1.values());
            let s = seen.store(of.2@, f, *left, g@);
            &&& seen.note < of.2@.len() && seen.is_of_note(of.2@[seen.note as int], left.value)
            &&& of.2@[seen.note as int].stores_itself() ==> seen.format is Bf16
                && left.array.element is U16
            &&& store_is(p, k, s) && is_of(seen.bytes, s.at)
            &&& pool_left(p, k, s, of.2@[seen.note as int])
            &&& of.2@[seen.note as int].stores_itself() ==> numbers_left(
                p,
                k,
                s,
                ((f.m)(seen.keys), (f.m)(seen.values)),
                of.2@[seen.note as int],
            )
        },
{
    let seen = find_pool(asked, of, writes, left)?;
    proof {
        asked.lemma_reads();
        let k = read_contract(*asked.contract);
        let own = Ty { element: left.array.element, shape: left.array.shape@ };
        assert(is_left(*of.0, of.1.kept_types(), launch_of(k), g@, *left));
        let s = seen.store(of.2@, of.1.values(), *left, g@);
        assert(s.at == seen.at(own) && is_of(seen.bytes, s.at));
    }
    Ok(seen)
}

/// **Whether pool `g` holds what output `o`, the keys or the values of node `j`, asks for.** Which
/// half it is only the view says, so the value is held against that half.
pub(crate) fn check_in_pool(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    (o, j): (usize, u64),
    left: &Left<'_>,
    g: Ghost<int>,
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        o < asked.contract.outputs@.len(),
        asked.contract.outputs@[o as int].source == OperandWire::Body(j),
        who.nodes@.len() == asked.contract.body@.len(),
        is_left(steps.it(), steps.kept_types(), read_launch(*asked.launch), g@, *left),
    ensures
        r is Ok ==> output_right(*f, *asked.contract, asked.tables(), *who, o as int),
{
    proof {
        reveal(read_operand);
    }
    let view = &asked.contract.outputs[o].view;
    let notes = f.notes();
    let writes = &asked.contract.events[0].writes;
    let module = f.module();
    let seen = pool_there(asked, (module, steps, notes), writes, left, g)?;
    let ghost k = read_contract(*asked.contract);
    let ghost s = seen.store(notes@, steps.values(), *left, g@);
    let ghost note = notes@[seen.note as int];
    // A store of ours has the bits of the node's numbers, a pinned kernel the numbers themselves.
    let called = notes[seen.note].storing().is_some();
    proof {
        asked.lemma_reads();
    }
    let Some(format) = format_of(asked.codecs, view.codec) else {
        return Err("a format that no program has");
    };
    if !same_element(format, seen.format) {
        return Err("a pool of numbers in another format than the output's");
    }
    let is_key = match check_half(&seen, view, 0) {
        Ok(()) => true,
        Err(_) => false,
    };
    if !is_key {
        check_half(&seen, view, 1)?;
    }
    let half: u64 = if is_key {
        0
    } else {
        1
    };
    assert(is_half(read_view(*view), seen.bytes, half as int));
    let v = if is_key {
        seen.keys
    } else {
        seen.values
    };
    let kept = if called {
        Element::Bf16
    } else {
        left.array.element
    };
    proof {
        assert(is_pool(s.at.t) && float_format(s.at.format)) by {
            reveal(store_is);
            reveal(store_lies);
            reveal(StoredRows::typed);
        }
        reveal(is_pool);
        assert(left.chip < f.it().chips && f.values().ty(left.value) == s.at.t) by {
            reveal(is_left);
        }
        lemma_stored_types(notes@, f.values(), seen.note as int);
    }
    check_held(asked, (f, steps), who, j, (v, left.chip), (kept, seen.format))?;
    proof {
        let c = *asked.contract;
        reveal(output_right);
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, c, asked.tables(), *who, u) && joins_everywhere(
                u,
                f.noted(),
                *who,
            ) implies u.output_owed(o as int) && u.output_tells(o as int) by {
            assert(u.p == module.program() && u.k == k);
            assert(u.k.outputs[o as int] == read_output(c.outputs@[o as int])) by {
                reveal(read_contract);
            }
            assert(u.k.body.len() == c.body@.len()) by {
                reveal(read_contract);
            }
            assert(read_view(*view).codec == (u.rd.codec)(format)) by {
                reveal(read_view);
                reveal(reads_codecs);
                assert(names_format(asked.codecs@[view.codec as int].id@, format));
            }
            lemma_names_rows(u.rd, read_view(*view), seen.bytes, s.at, half as int);
            assert(note.asks(u.rd)) by {
                reveal(kernels_keep);
            }
            assert(leaves_rows(u.p, u.rd, u.k, s)) by {
                reveal(pool_left);
            }
            reveal(has_node_in_each);
            if called {
                let given = ((f.values().m)(seen.keys), (f.values().m)(seen.values));
                lemma_left_has_node(u, s, (half as int, j as int), given, note);
            } else {
                assert(half_kept(s, half as int) == f.it().m(v));
            }
            assert(is_kept_there(u, s, half as int, o as int, j as nat));
            lemma_store_owes_nothing(u, s, half as int, o as int, j as nat);
        }
    }
    Ok(())
}

} // verus!
