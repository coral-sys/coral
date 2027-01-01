//! **An operand that goes on by every `k`-th row of its request** (`lemma_extended_by`): the
//! members that a port shows, and behind them a node's values of some rows of this call, which
//! stand `k` rows apart. The entries of closed blocks go on so: the row that closes a block makes
//! its entry, and the next one is made `k` rows on.
//!
//! [`super::lists`] has the operand that goes on with each row up to the reader; it is this one
//! with `k` = 1 and the reader as the last.
#[cfg(verus_keep_ghost)]
use super::{compose::*, lists::*, rows::*};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::HloNum, ops::*, unit::*, wire::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::{kernel_contract::*, memory::*},
    model::eval::Tensor,
};
use vstd::prelude::*;

verus! {

/// **The row of the call that made member `j`** of a list with `n` members, where row `last` made
/// the last one and each stands `every` rows behind the next.
pub(crate) open spec fn made_by(last: int, every: int, n: int, j: int) -> int {
    last - every * (n - 1 - j)
}

/// **The list `old`, and behind it the rows of `new` that made the further members**, up to
/// `many` members in all; `last` is the row that made the last one.
pub(crate) open spec fn gone_on_by(
    old: ListMeaning,
    new: HloMeaning,
    (many, last): (FirstRow, FirstRow),
    every: int,
) -> ListMeaning {
    |w: RunStart, c: int, i: int|
        {
            let (had, n) = (old(w, c, i).len() as int, many(w, i));
            old(w, c, i) + Seq::new(
                (n - had) as nat,
                |x: int| numbers_of_row(new(w), c, made_by(last(w, i), every, n, had + x)),
            )
        }
}

/// What a contract's two sums of such an operand are in each run: how many members there are, and
/// which row made the last. There are no fewer than the port has, and each row that made a further
/// one is a row of the call, up to the reader.
#[verifier::opaque]
pub(crate) open spec fn goes_on_so(
    u: Lowered,
    (p, count, own): (nat, Affine, OwnItems),
    (many, last): (FirstRow, FirstRow),
) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            let w = u.start(r);
            let had = member_count(r.m0, r.args, u.k.inputs[p as int], i);
            &&& carry_eval(r.m0, r.args, u.k, p, count, i) == Some(many(w, i))
            &&& carry_eval(r.m0, r.args, u.k, p, own.last, i) == Some(last(w, i))
            &&& had <= many(w, i)
            &&& forall|j: int|
                had <= j < many(w, i) ==> 0 <= #[trigger] made_by(
                    last(w, i),
                    own.every as int,
                    many(w, i),
                    j,
                ) <= i
        }
}

/// A list with some known rows behind it is known, and its tensors are both's. The rows may be of
/// another float type than the list: a number is known in either or in none.
proof fn lemma_rows_behind(
    (of, l): (Element, Seq<TensorNumbers>),
    (v, c): (HloValue, int),
    at: spec_fn(int) -> int,
    n: int,
)
    requires
        is_list(of, l) && float_format(v.ty.element) == float_format(of) && 0 <= n,
        forall|x: int| 0 <= x < n ==> is_row(v, c, #[trigger] at(x)),
    ensures
        ({
            let all = l + Seq::new(n as nat, |x: int| numbers_of_row(v, c, at(x)));
            &&& is_list(of, all)
            &&& list_of(all) == list_of(l) + Seq::new(n as nat, |x: int| row_of(v, c, at(x)))
        }),
{
    let new = Seq::new(n as nat, |x: int| numbers_of_row(v, c, at(x)));
    let all = l + new;
    assert(new.len() == n);
    assert forall|j: int, e: int| 0 <= j < all.len() && 0 <= e < all[j].len() implies is_known(
        of,
        #[trigger] all[j].get(e),
    ) by {
        if j < l.len() {
            assert(all[j] == l[j]);
            reveal(is_list);
            assert(is_known(of, l[j].get(e)));
        } else {
            let x = j - l.len();
            assert(0 <= x < n);
            assert(is_row(v, c, at(x)));
            assert(all[j] == numbers_of_row(v, c, at(x)));
            reveal(is_row);
            assert(is_known(v.ty.element, cell(v, c, at(x), e)));
        }
    }
    assert(is_list(of, all)) by {
        reveal(is_list);
    }
    let want = list_of(l) + Seq::new(n as nat, |x: int| row_of(v, c, at(x)));
    reveal(list_of);
    assert forall|j: int| 0 <= j < all.len() implies list_of(all)[j] == want[j] by {
        if j >= l.len() {
            reveal(row_of);
            assert(list_of(all)[j] =~= want[j]);
        }
    }
    assert(list_of(all) =~= want);
}

/// **What is known of the reader's request is known of the row that made a member**: the row is
/// the reader or one that it takes from.
pub(crate) proof fn lemma_maker_told(
    u: Lowered,
    (b, a): (int, int),
    o: (nat, nat, Affine, OwnItems),
    (r, i): (ProgramLaunch, int),
    (n, last, j): (int, int, int),
)
    requires
        0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len(),
        u.k.body[b].args[a] == (Operand::Extended { init: o.0, body: o.1, count: o.2, own: o.3 }),
        u.item(r, i) && u.request_known(r, i, b),
        carry_eval(r.m0, r.args, u.k, o.0, o.2, i) == Some(n),
        carry_eval(r.m0, r.args, u.k, o.0, o.3.last, i) == Some(last),
        member_count(r.m0, r.args, u.k.inputs[o.0 as int], i) <= j < n,
        0 <= made_by(last, o.3.every as int, n, j) <= i,
    ensures
        ({
            let h = made_by(last, o.3.every as int, n, j);
            u.item(r, h) && u.request_known(r, h, b)
        }),
{
    let (ev, h) = (u.unit(r), made_by(last, o.3.every as int, n, j));
    assert(entry(ev) == r.m0 && ev.args == r.args);
    if h < i {
        assert(takes_from(u.k, ev, i, h)) by {
            reveal(takes_from);
            lemma_takes_member(u.k, ev, i, (b, a), h, j);
        }
        lemma_takes_from_its_request(u.k, ev, i, h);
        lemma_known_of_each_row(u, r, i, b, h);
        assert(u.item(r, h)) by {
            reveal(Lowered::request_known);
        }
    }
}

/// The value that made a member is known: the row is the reader or one that it takes from.
proof fn lemma_maker_known(
    u: Lowered,
    (b, a): (int, int),
    o: (nat, nat, Affine, OwnItems),
    (r, i): (ProgramLaunch, int),
    (n, last, j): (int, int, int),
)
    requires
        0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len() && o.1 < b,
        u.k.body[b].args[a] == (Operand::Extended { init: o.0, body: o.1, count: o.2, own: o.3 }),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
        carry_eval(r.m0, r.args, u.k, o.0, o.2, i) == Some(n),
        carry_eval(r.m0, r.args, u.k, o.0, o.3.last, i) == Some(last),
        member_count(r.m0, r.args, u.k.inputs[o.0 as int], i) <= j < n,
        0 <= made_by(last, o.3.every as int, n, j) <= i,
    ensures
        u.node_known(r, made_by(last, o.3.every as int, n, j), o.1 as int),
{
    let (ev, h) = (u.unit(r), made_by(last, o.3.every as int, n, j));
    assert(entry(ev) == r.m0 && ev.args == r.args);
    if h < i {
        assert(takes_from(u.k, ev, i, h)) by {
            reveal(takes_from);
            lemma_takes_member(u.k, ev, i, (b, a), h, j);
        }
        lemma_takes_from_its_request(u.k, ev, i, h);
        assert(u.nodes_known(r, h, b)) by {
            reveal(Lowered::sources_known);
            reveal(Lowered::request_known);
        }
    }
    reveal(Lowered::nodes_known);
}

/// **Such an operand is that list**: the port's members, and behind them the node's values of the
/// rows that made the further ones.
pub(crate) proof fn lemma_extended_by(
    u: Lowered,
    (b, a): (int, int),
    o: (nat, nat, Affine, OwnItems),
    (of, old): (Element, ListMeaning),
    (many, last): (FirstRow, FirstRow),
)
    requires
        0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len(),
        u.k.body[b].args[a] == (Operand::Extended { init: o.0, body: o.1, count: o.2, own: o.3 }),
        o.0 < u.k.inputs.len() && o.1 < b,
        u.nodes[o.1 as int].chip == u.nodes[b].chip,
        forall|w: RunStart|
            float_format((#[trigger] (u.nodes[o.1 as int].m)(w)).ty.element) == float_format(of),
        u.port_lists(o.0 as int, u.nodes[b].chip, of, old),
        goes_on_so(u, (o.0, o.2, o.3), (many, last)),
    ensures
        u.operand_is(
            b,
            a,
            OperandMeaning::List(
                of,
                gone_on_by(old, u.nodes[o.1 as int].m, (many, last), o.3.every as int),
            ),
        ),
{
    reveal(tensors_at);
    let (node, chip, every) = (u.nodes[o.1 as int].m, u.nodes[b].chip, o.3.every as int);
    let all = gone_on_by(old, node, (many, last), every);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies u.operand_there((r, i), (b, a), OperandMeaning::List(of, all), chip) by {
        let (w, ev) = (u.start(r), u.unit(r));
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let (had, n, l) = (old(w, chip, i), many(w, i), last(w, i));
        assert(u.item(r, i));
        assert(is_list(of, had) && ins[o.0 as int] == list_of(had)) by {
            reveal(Lowered::port_lists);
        }
        assert(port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[o.0 as int], i) is Some);
        let count = member_count(r.m0, r.args, u.k.inputs[o.0 as int], i);
        assert(ins[o.0 as int].len() == count);
        assert(had.len() == count) by {
            reveal(list_of);
        }
        reveal(goes_on_so);
        let at = |x: int| made_by(l, every, n, had.len() + x);
        let stored = |x: int| ev.body_values[(at(x), o.1 as int)];
        let shown = |x: int| row_of(node(w), chip, at(x));
        assert forall|x: int| 0 <= x < n - had.len() implies is_row(node(w), chip, #[trigger] at(x))
            && stored(x) == shown(x) by {
            assert(0 <= made_by(l, every, n, had.len() + x) <= i);
            lemma_maker_known(u, (b, a), o, (r, i), (n, l, had.len() + x));
            assert(u.node_known(r, at(x), o.1 as int));
        }
        lemma_rows_behind((of, had), (node(w), chip), at, n - had.len());
        let (one, two) = (
            Seq::new((n - had.len()) as nat, stored),
            Seq::new((n - had.len()) as nat, shown),
        );
        assert(one =~= two) by {
            assert forall|x: int| 0 <= x < n - had.len() implies one[x] == two[x] by {
                assert(is_row(node(w), chip, at(x)));
            }
        }
        assert(all(w, chip, i) =~= had + Seq::new(
            (n - had.len()) as nat,
            |x: int| numbers_of_row(node(w), chip, at(x)),
        ));
        reveal(extended_vals);
        let vals = operand_vals(u.k, ev, ins, i, u.k.body[b].args[a]);
        assert(entry(ev) == r.m0 && ev.args == r.args);
        assert(vals.len() == n);
        assert(vals =~= list_of(had) + two) by {
            assert forall|j: int| had.len() <= j < n implies vals[j] == two[j - had.len()] by {
                assert(stored(j - had.len()) == shown(j - had.len()));
            }
        }
    }
    reveal(Lowered::operand_is);
}

} // verus!
