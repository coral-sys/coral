//! **The storing call stands where our own store and the reading call stand**
//! ([`super::storing_call`], [`super::attention_stores`]): the arrays of the call in one run
//! (`storing_at`); a store of our own that leaves the same pool (`own_left`, by the rows that the
//! kernel left, `rows_left`); what is stored of a row reads back as its numbers
//! (`lemma_left_reads_back`); and the rows that come back are the operator's exact values over that
//! pool (`lemma_row_attended_behind`).
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::is_listed_with, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*,
    attention::*,
    attention_stores::*,
    known_kernels::{lemma_request_of, request_of},
    member_list::reads_back,
    rows::*,
    store::*,
    storing_call::*,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::attention_exact;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::lemma_mul_is_commutative,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The call in one run
/// What chip `chip` gives the kernel in a run.
pub(crate) open spec fn storing_at(
    call: PinnedCall,
    x: StoringArrays,
    w: RunStart,
    chip: int,
) -> StoringCall {
    StoringCall { z: storing_sizes(call), xs: means::all_in(handed_to_store(call, x), w), chip }
}

/// The type of the rows that a store of our own would be given.
pub(crate) open spec fn left_type(call: PinnedCall) -> Ty {
    Ty { element: Element::U16, shape: new_rows_of(call).shape }
}

/// **The rows as the kernel left them in the pool**, the keys (`half` 0) or the values: at row `t`
/// what stands at its place behind the call, as a row of the last request that it is of. Where the
/// requests' rows stand one behind the other it is of one alone (`lemma_one_request`), so which one
/// is looked at first does not matter (`lemma_is_one_step`); a row of none gets nothing that is
/// asked for.
pub(crate) open spec fn rows_left(
    call: PinnedCall,
    x: StoringArrays,
    chip: int,
    half: int,
) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: left_type(call),
            at: |c: int, i: HloIndex|
                {
                    let s = storing_at(call, x, w, chip);
                    let r = request_of(s.before(), i[0], s.z.requests);
                    let (page, at) = s.place_of_row(i[0], r);
                    s.left(w, call.kernel(), seq![page, at, 0, half, i[1]])
                },
        }
}

/// The operands' types, and what the call is asked and gives, in the module's own shapes.
pub(crate) proof fn lemma_storing_stands(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    (out, left): (HloMeaning, HloMeaning),
    w: RunStart,
    chip: int,
)
    requires
        stores_and_attends(call, words, x, (out, left)) && w.exact,
    ensures
        ({
            let s = storing_at(call, x, w, chip);
            let behind = s.behind(w, call.kernel());
            &&& is_storing(call, s.z) && words_fit(words, s.z) && s.typed(call) && s.xs.len() == 7
            &&& asks_rows(behind, w, x.queries)
            &&& out(w).ty.shape.len() == 2 && out(w).ty.shape[1] == s.z.heads * s.z.dim
            &&& float_format(out(w).ty.element)
            &&& forall|t: int, e: int|
                0 <= t < s.z.rows && 0 <= e < s.z.heads * s.z.dim ==> #[trigger] cell(
                    out(w),
                    chip,
                    t,
                    e,
                ) == s.given(w, call.kernel(), t, e / s.z.dim, e % s.z.dim)
        }),
{
    reveal(stores_and_attends);
    lemma_storing_types(call);
    reveal(typed_as);
    let s = storing_at(call, x, w, chip);
    let behind = s.behind(w, call.kernel());
    let qt = call.inputs@[0].spec();
    let (rows, heads, dim) = (qt.shape[0], qt.shape[1], qt.shape[2]);
    assert(s.typed(call)) by {
        reveal(StoringCall::typed);
        assert forall|i: int| 0 <= i < s.xs.len() implies (#[trigger] s.xs[i]).ty
            == call.inputs@[i].spec() by {
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6);
        }
    }
    assert(behind.xs[0] == s.xs[0]);
    assert(asks_rows(behind, w, x.queries)) by {
        reveal(asks_rows);
        assert forall|t: int, e: int|
            0 <= t < rows && 0 <= e < heads * dim implies #[trigger] behind.asked(t, e) == cell(
            (x.queries)(w),
            chip,
            t,
            e,
        ) by {
            lemma_head_place(rows, heads, dim, t, e);
        }
    }
    let given = means::called(call.kernel(), handed_to_store(call, x), 0, qt);
    assert forall|t: int, e: int| 0 <= t < rows && 0 <= e < heads * dim implies #[trigger] cell(
        out(w),
        chip,
        t,
        e,
    ) == s.given(w, call.kernel(), t, e / dim as int, e % dim as int) by {
        lemma_head_place(rows, heads, dim, t, e);
        assert((given(w).at)(chip, seq![t, e / dim as int, e % dim as int]) == s.given(
            w,
            call.kernel(),
            t,
            e / dim as int,
            e % dim as int,
        ));
    }
}

/// Number `e` of the key or the value of row `t` is the one that the module's own rows have.
proof fn lemma_new_number(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    made: (HloMeaning, HloMeaning),
    w: RunStart,
    chip: int,
    (half, t, e): (int, int, int),
)
    requires
        stores_and_attends(call, words, x, made) && w.exact,
        0 <= half < 2 && 0 <= t < storing_sizes(call).rows && 0 <= e < storing_sizes(call).dim,
    ensures
        storing_at(call, x, w, chip).new_number(half, t, e) == cell(
            if half == 0 {
                (x.keys)(w)
            } else {
                (x.values)(w)
            },
            chip,
            t,
            e,
        ),
{
    reveal(stores_and_attends);
    lemma_storing_types(call);
    reveal(typed_as);
    let qt = call.inputs@[0].spec();
    let (rows, dim) = (qt.shape[0], qt.shape[2]);
    lemma_head_place(rows, 1, dim, t, e);
    vstd::arithmetic::div_mod::lemma_small_mod(e as nat, dim as nat);
    vstd::arithmetic::div_mod::lemma_basic_div(e, dim as int);
    let s = storing_at(call, x, w, chip);
    assert(s.xs[1] == (means::reshape(x.keys, call.inputs@[1].spec()))(w));
    assert(s.xs[2] == (means::reshape(x.values, call.inputs@[2].spec()))(w));
}

// ---------------------------------------------------------------- A store that leaves the same
/// Row `r` of a store goes to the row of the pool that index `i` is in.
pub(crate) open spec fn goes_there(
    a: StoreArrays,
    t: Ty,
    rows: u64,
    w: RunStart,
    c: int,
    i: HloIndex,
    r: int,
) -> bool {
    0 <= r < rows && index_at((a.slots)(w), c, r) == HloNum::Int(i[0] * t.shape[1] + i[1])
}

/// The last row below `n` that goes there; -1 where there is none.
pub(crate) open spec fn row_gone_there(
    a: StoreArrays,
    t: Ty,
    rows: u64,
    w: RunStart,
    c: int,
    i: HloIndex,
    n: int,
) -> int
    decreases n,
{
    if n <= 0 {
        -1
    } else if goes_there(a, t, rows, w, c, i, n - 1) {
        n - 1
    } else {
        row_gone_there(a, t, rows, w, c, i, n - 1)
    }
}

/// Where one of them goes there, that is one that does.
proof fn lemma_row_gone_there(
    (a, t, rows): (StoreArrays, Ty, u64),
    w: RunStart,
    c: int,
    i: HloIndex,
    n: int,
    r: int,
)
    requires
        0 <= r < n && goes_there(a, t, rows, w, c, i, r),
    ensures
        goes_there(a, t, rows, w, c, i, row_gone_there(a, t, rows, w, c, i, n)),
    decreases n,
{
    if !goes_there(a, t, rows, w, c, i, n - 1) {
        lemma_row_gone_there((a, t, rows), w, c, i, n - 1, r);
    }
}

/// **Of the rows of a step one alone goes there**: no two slots are one, which each step is asked.
/// So the last one that goes there is the one.
proof fn lemma_one_goes_there(
    (a, t, rows): (StoreArrays, Ty, u64),
    w: RunStart,
    c: int,
    live: int,
    i: HloIndex,
    r: int,
)
    requires
        t.shape.len() == 5 && (a.slots)(w).ty.shape == seq![rows],
        slots_asked((a.slots)(w), c, live, t.shape[0] * t.shape[1]),
        0 <= i[0] && 0 <= i[1],
        goes_there(a, t, rows, w, c, i, r),
    ensures
        forall|q: int| #[trigger] goes_there(a, t, rows, w, c, i, q) ==> q == r,
        row_gone_there(a, t, rows, w, c, i, rows as int) == r,
{
    let slots = (a.slots)(w);
    assert(0 <= i[0] * t.shape[1]) by {
        vstd::arithmetic::mul::lemma_mul_nonnegative(i[0], t.shape[1] as int);
    }
    assert forall|q: int| #[trigger] goes_there(a, t, rows, w, c, i, q) implies q == r by {
        reveal(slots_asked);
        reveal(slots_apart);
        reveal(none_past);
        assert(slot_of(slots, c, r) == slot_of(slots, c, q));
        assert(slot_of(slots, c, r) >= 0);
    }
    lemma_row_gone_there((a, t, rows), w, c, i, rows as int, r);
}

/// **The pool that our own store would leave** of these arrays: at each row's slot its key and
/// value, and else what was there. At a place where a row goes it is that row's, since no second
/// one goes there in a step that is asked for (`lemma_one_goes_there`).
pub(crate) open spec fn own_left(t: Ty, rows: u64, a: StoreArrays) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: t,
            at: |c: int, i: HloIndex|
                {
                    let r = row_gone_there(a, t, rows, w, c, i, rows as int);
                    if goes_there(a, t, rows, w, c, i, r) {
                        cell(
                            if i[2] == 0 {
                                (a.keys)(w)
                            } else {
                                (a.values)(w)
                            },
                            c,
                            r,
                            i[3] * t.shape[4] + i[4],
                        )
                    } else {
                        ((a.pool)(w).at)(c, i)
                    }
                },
        }
}

/// It is a store, so there is one.
pub(crate) proof fn lemma_own_left(t: Ty, rows: u64, a: StoreArrays)
    requires
        t.shape.len() == 5,
        forall|w: RunStart| (#[trigger] (a.slots)(w)).ty.shape == seq![rows],
    ensures
        stores(t, rows, a, own_left(t, rows, a)),
{
    let out = own_left(t, rows, a);
    reveal(stores);
    assert forall|w: RunStart, c: int, live: int, x: PoolElement| #[trigger]
        slots_asked((a.slots)(w), c, live, t.shape[0] * t.shape[1]) && slots_asked_everywhere(
            (a.slots)(w),
            w.chips,
            t.shape[0] * t.shape[1],
        ) && inside(t.shape, x.index()) implies #[trigger] stored_at(t, rows, a, out, w, c, x) by {
        let (slots, i) = ((a.slots)(w), x.index());
        assert(slots.ty.shape == seq![rows]);
        assert(0 <= i[0] && 0 <= i[1]) by {
            reveal(inside);
        }
        assert forall|r: int|
            0 <= r < rows && #[trigger] index_at(slots, c, r) == HloNum::Int(x.slot(t)) implies (
        out(w).at)(c, i) == cell(
            if x.half == 0 {
                (a.keys)(w)
            } else {
                (a.values)(w)
            },
            c,
            r,
            x.in_row(t),
        ) by {
            assert(goes_there(a, t, rows, w, c, i, r));
            lemma_one_goes_there((a, t, rows), w, c, live, i, r);
        }
        if forall|r: int|
            0 <= r < rows ==> #[trigger] index_at(slots, c, r) != HloNum::Int(x.slot(t)) {
            assert forall|r: int| !#[trigger] goes_there(a, t, rows, w, c, i, r) by {
                if 0 <= r < rows {
                    assert(index_at(slots, c, r) != HloNum::Int(x.slot(t)));
                }
            }
        }
        reveal(stored_at);
    }
}

/// **The storing call is the step's**, against a store of our own that is given the rows as the
/// kernel left them. It holds in both readings: the pool is integers.
pub(crate) proof fn lemma_is_one_step(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    made: (HloMeaning, HloMeaning),
    w: RunStart,
    y: ReadAfterStore,
)
    requires
        stores_and_attends(call, words, x, made),
        y.call == storing_at(call, x, w, y.call.chip).behind(w, call.kernel()),
        y.t == pool_kept(call) && y.from.pool == x.pool,
        y.from.keys == rows_left(call, x, y.call.chip, 0),
        y.from.values == rows_left(call, x, y.call.chip, 1),
        y.call.tables_right(y.live),
    ensures
        of_one_step(storing_at(call, x, w, y.call.chip), y, w, call.kernel()),
{
    let (chip, k) = (y.call.chip, call.kernel());
    let s = storing_at(call, x, w, chip);
    reveal(stores_and_attends);
    lemma_storing_types(call);
    reveal(typed_as);
    let pt = call.inputs@[3].spec();
    assert(s.xs[3] == (means::reshape(x.pool, pt))(w));
    assert forall|i: PoolElement| inside(y.t.shape, i.index()) implies #[trigger] ((y.from.pool)(
        w,
    ).at)(chip, i.index()) == (s.xs[3].at)(
        chip,
        seq![i.page, i.position, i.head, i.half, i.number],
    ) by {
        lemma_half_place(pt.shape[0], pt.shape[1], pt.shape[4], i.index());
    }
    assert(y.call.rows_by_request(y.live)) by {
        reveal(PagedCall::tables_right);
    }
    assert forall|t: int, r: int, half: int, e: int|
        #![trigger s.before().is_row_of(t, r), left_for(y, w, half, t, e)]
        s.before().is_row_of(t, r) && 0 <= half < 2 && 0 <= e < s.z.dim implies left_for(
        y,
        w,
        half,
        t,
        e,
    ) == s.left(w, k, seq![s.place_of_row(t, r).0, s.place_of_row(t, r).1, 0, half, e]) by {
        let i = seq![t, e];
        let q = request_of(s.before(), i[0], s.z.requests);
        lemma_request_of(s.before(), i[0], r, s.z.requests);
        assert(y.call.xs[4] == s.before().xs[4]);
        assert(y.call.is_row_of(t, r) && y.call.is_row_of(t, q));
        lemma_one_request(y.call, y.live, t, r, q);
    }
    reveal(of_one_step);
}

// ---------------------------------------------------------------- What comes back
/// **What the kernel left of a row reads back as the row's numbers.**
pub(crate) proof fn lemma_left_reads_back(
    (call, words): (PinnedCall, Seq<nat>),
    x: StoringArrays,
    made: (HloMeaning, HloMeaning),
    w: RunStart,
    y: ReadAfterStore,
    (t, r): (int, int),
    half: int,
)
    requires
        stores_and_attends(call, words, x, made) && w.exact && kernel_stores(w, call),
        is_listed_with(call.kernel(), storing_sizes(call).dim),
        0 <= y.call.chip < w.chips && 0 <= half < 2,
        of_one_step(storing_at(call, x, w, y.call.chip), y, w, call.kernel()) && launch_says(y, w),
        y.call.is_row_of(t, r),
    ensures
        reads_back(
            w,
            if half == 0 {
                x.keys
            } else {
                x.values
            },
            if half == 0 {
                y.from.keys
            } else {
                y.from.values
            },
            (y.call.chip, t),
        ),
{
    reveal(reads_back);
    let (chip, k) = (y.call.chip, call.kernel());
    let s = storing_at(call, x, w, chip);
    let new = if half == 0 {
        x.keys
    } else {
        x.values
    };
    lemma_storing_stands(call, words, x, made, w, chip);
    assert(0 < s.z.page && 0 < s.z.dim) by {
        reveal(is_storing);
    }
    lemma_places_from_slots(s, y, w, k);
    let (b, c) = (s.before(), s.behind(w, k));
    assert(y.call == c && s.xs[3].ty == call.inputs@[3].spec()) by {
        reveal(of_one_step);
        reveal(StoringCall::typed);
    }
    assert(b.xs[4] == c.xs[4] && b.xs[3] == c.xs[3] && b.xs[2] == c.xs[2]);
    assert(b.is_row_of(t, r));
    lemma_place_of_row(b, y.live, t, r);
    let (page, at) = s.place_of_row(t, r);
    lemma_place_inside(call, s, y.live, (t, r));
    assert(new(w).ty.shape[1] == s.z.dim) by {
        reveal(stores_and_attends);
        reveal(typed_as);
    }
    assert forall|e: int|
        0 <= e < new(w).ty.shape[1] && (#[trigger] cell(
            new(w),
            chip,
            t,
            e,
        )) is Real implies rebitten(
        w.decode,
        cell(
            if half == 0 {
                (y.from.keys)(w)
            } else {
                (y.from.values)(w)
            },
            chip,
            t,
            e,
        ),
        Element::U16,
        Element::Bf16,
    ) == cell(new(w), chip, t, e) by {
        lemma_new_number(call, words, x, made, w, chip, (half, t, e));
        assert(inside(s.xs[3].ty.shape, seq![page, at, 0, half, e])) by {
            reveal(stores_and_attends);
            lemma_storing_types(call);
            reveal(inside);
        }
        lemma_a_new_row_reads_back(s, w, call, y.live, (t, r), (half, e));
        assert(left_for(y, w, half, t, e) == s.left(w, k, seq![page, at, 0, half, e])) by {
            reveal(of_one_step);
        }
    }
}

/// A row's place is one of the pool.
proof fn lemma_place_inside(call: PinnedCall, s: StoringCall, live: int, (t, r): (int, int))
    requires
        is_storing(call, s.z) && s.typed(call) && s.before().tables_right(live),
        s.before().is_row_of(t, r) && 0 <= s.before().position(t, r) < s.before().len(r),
    ensures
        0 <= s.place_of_row(t, r).0 < s.z.pages,
        0 <= s.place_of_row(t, r).1 < s.z.page,
{
    let (b, j) = (s.before(), s.before().position(t, r));
    assert(0 < s.z.page) by {
        reveal(is_storing);
    }
    assert(b.lengths_right() && b.pages_right()) by {
        reveal(PagedCall::tables_right);
    }
    assert(j < s.z.listed * s.z.page) by {
        reveal(PagedCall::lengths_right);
        assert(b.len(r) <= s.z.listed * s.z.page);
    }
    lemma_mod_bound(j, s.z.page);
    lemma_div_pos_is_pos(j, s.z.page);
    lemma_mul_is_commutative(s.z.listed, s.z.page);
    lemma_multiply_divide_lt(j, s.z.page, s.z.listed);
    assert(0 <= b.listed(r, j / s.z.page) < s.z.pages) by {
        reveal(PagedCall::pages_right);
    }
}

/// **The rows that come back are the operator's exact values** over the pool as the kernel leaves
/// it, for a row whose query is numbers and whose request is whole there.
pub(crate) proof fn lemma_row_attended_behind(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    (out, given): (HloMeaning, HloMeaning),
    w: RunStart,
    (y, left): (ReadAfterStore, HloMeaning),
    (t, r): (int, int),
)
    requires
        stores_and_attends(call, words, x, (out, given)) && w.exact,
        kernel_attends_behind(w, call) && is_listed_with(call.kernel(), storing_sizes(call).dim)
            && 0 <= y.call.chip < w.chips,
        of_one_step(storing_at(call, x, w, y.call.chip), y, w, call.kernel()) && launch_says(y, w),
        stands_behind(y, w, left),
        y.call.is_row_of(t, r) && r < y.served && is_row((x.queries)(w), y.call.chip, t),
        y.call.request_whole(w, r),
    ensures
        attention_exact(words, taken_by(y, w, x.queries, t, r)) matches Some(v) ==> is_row(
            out(w),
            y.call.chip,
            t,
        ) && row_of(out(w), y.call.chip, t) == v,
{
    let (chip, k) = (y.call.chip, call.kernel());
    let s = storing_at(call, x, w, chip);
    let (b, c, z) = (s.before(), y.call, s.z);
    let ins = taken_by(y, w, x.queries, t, r);
    lemma_storing_stands(call, words, x, (out, given), w, chip);
    assert(0 < z.heads && 0 < z.dim && 0 < z.page) by {
        reveal(is_storing);
    }
    assert(c == s.behind(w, k)) by {
        reveal(of_one_step);
    }
    assert(c.tables_right(y.live)) by {
        reveal(stands_behind);
    }
    lemma_places_from_slots(s, y, w, k);
    assert(b.xs[4] == c.xs[4] && b.xs[3] == c.xs[3] && b.xs[0] == c.xs[0]);
    assert(b.is_row_of(t, r));
    lemma_place_of_row(c, y.live, t, r);
    lemma_same_operands(y, w, left, x.queries, (t, r));
    lemma_words(words, z, ins);
    assert(c.attended(w, t, r) == attention_exact(words, ins));
    assert(b.query_known(t)) by {
        reveal(PagedCall::query_known);
        reveal(asks_rows);
        reveal(is_row);
        assert forall|e: int| 0 <= e < z.heads * z.dim implies (#[trigger] b.asked(
            t,
            e,
        )) is Real by {
            assert(c.asked(t, e) == cell((x.queries)(w), chip, t, e));
        }
    }
    if let Some(v) = attention_exact(words, ins) {
        assert forall|e: int| 0 <= e < z.heads * z.dim implies #[trigger] cell(out(w), chip, t, e)
            == HloNum::Real(v[e]) by {
            let (h, n) = (e / z.dim, e % z.dim);
            lemma_fundamental_div_mod(e, z.dim);
            lemma_mod_bound(e, z.dim);
            lemma_div_pos_is_pos(e, z.dim);
            lemma_mul_is_commutative(z.heads, z.dim);
            lemma_mul_is_commutative(z.dim, h);
            lemma_multiply_divide_lt(e, z.dim, z.heads);
            assert(s.given(w, k, t, h, n) == HloNum::Real(v[h * z.dim + n])) by {
                reveal(kernel_attends_behind);
            }
        }
        reveal(is_row);
        reveal(row_of);
        assert(row_of(out(w), chip, t) =~= v);
    }
}

} // verus!
