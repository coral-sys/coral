//! **A port with the stored positions of a request from before the record**
//! (`PortReach::BeforeRecord`), for the names proof. A unit that runs the whole step computes
//! itself what its batch tokens add to a request's chain, so such a port has the same members for
//! every batch token of the request: the steps of the chain ahead of the record's own.
//!
//! **One form for the whole chain, a window and blocks.** Member `j` of the read is the step that
//! ends block `j`, of `k` steps, counted from the first step `y` that the batch token reads
//! (`read_steps`). Behind a window `k` is 1 and `y` is the window's first step
//! (`first_in_window`); else `y` is 0, and where a member is a position `k` is 1. The port has the
//! members that end before the record (`held_members`), and `k` is the number in its own guard
//! (`member_block`).
//!
//! No operand reads the port by itself. One that goes on with the unit's own values does
//! (`Operand::Extended`), and it takes three things from here (`before_record_at`): how many
//! members the port has, which step each member of the operand is by the port's name, and how many
//! members the operand has in all, with the item that computed the last one (`goes_on_counted`).
//! The name goes on past the port's own members, to the positions that the record computes.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::exact::lemma_last_members;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{
    closing_place, held_members, lemma_closed_count, lemma_held_count, lemma_held_in_read,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::members_to_own;
#[cfg(verus_keep_ghost)]
use coral_plan_units::counted_rows::{goes_on_from, lemma_closed_is_the_count, lemma_word_is_the_count};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::is_per_gpu_count;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_read::count_to_own;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{carry_eval, OwnItems};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::up_to_reader;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::lemma_up_to_reader;

verus! {

/// The first of `n` steps in a row that a read of the last `window` of them has; 0 where it reads
/// them all.
// verus-lint: allow(no-new-open-spec): one difference, not below 0
pub(in crate::session::names) open spec fn first_in_window(n: int, window: Option<u64>) -> int {
    match window {
        Some(w) => if n <= w {
            0
        } else {
            n - w
        },
        None => 0,
    }
}

/// The steps of the chain `c` that each end a block of `k`, of the `m` steps from step `y` on.
// verus-lint: allow(no-new-open-spec): one list, by the place of each member
pub(in crate::session::names) open spec fn read_steps(
    c: Seq<StepId>,
    y: int,
    k: int,
    m: int,
) -> Seq<StepId> {
    Seq::new((m / k) as nat, |j: int| c[y + closing_place(k, j)])
}

/// **The terms of an operand that goes on from port `at.0`, at item `at.1`**, for a read of `to.0`
/// steps, of which the first would be of item `to.1`: it has a member for each whole block of them,
/// and the item that ends the last block computed the last one.
#[verifier::opaque]
pub(in crate::session::names) open spec fn goes_on_counted(
    x: NamedUnit,
    at: (int, int),
    (count, own): (Affine, OwnItems),
    to: (int, int),
) -> bool {
    let k = member_block(x.contract.inputs[at.0].view);
    let n = to.0 / k;
    &&& own.every == k
    &&& carry_eval(x.memory, x.args, x.contract, at.0 as nat, count, at.1) == Some(n)
    &&& carry_eval(x.memory, x.args, x.contract, at.0 as nat, own.last, at.1) == Some(
        to.1 + k * n - 1,
    )
}

/// **What port `p` has at batch token `r` of batched request `s`**, with `old` the length of the
/// request's chain before the record and `y` the first step that the batch token reads: the members
/// that end before the record. The port's target names each member of a read up to the batch token,
/// those past the port's own too, and an operand that goes on from the port has just these
/// (`goes_on_counted`).
#[verifier::opaque]
pub(in crate::session::names) open spec fn before_record_at(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    p: int,
    s: int,
    r: int,
    y: int,
) -> bool {
    let (first, old) = (first_token_index(b, s), b[s].chain.len() - b[s].count);
    let (k, m) = (member_block(x.contract.inputs[p].view), old + r + 1 - y);
    &&& k >= 1 && 0 <= y < old + r + 1
    &&& member_count(x.memory, x.args, x.contract.inputs[p], first + r) == held_members(k, old - y)
    &&& members_are(x, first + r, p, read_steps(b[s].chain, y, k, m))
    &&& forall|count: Affine, own: OwnItems| #[trigger]
        goes_on_from(x.contract, p, count, own) && affine_pinned(count, 1) && affine_pinned(
            own.last,
            1,
        ) ==> goes_on_counted(x, (p, first + r), (count, own), (m, first + y - old))
}

/// In a unit whose items are the batch tokens, the count of the items reads no coordinate, and it
/// has a value if there is an item.
proof fn lemma_items_plain(x: NamedUnit, n: KeyParts, i: int)
    requires
        unit_checked(x, n) && batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= i < x.items(),
    ensures
        linear_dims_below(x.contract.items.linear, 0),
        eval_linear(x.args, Seq::empty(), x.contract.items.linear) == Some(x.items()),
{
    let items = x.contract.items;
    assert(item_key_ok(n, x.contract, x.binding)) by {
        reveal(unit_keys_ok);
    }
    reveal(item_key_ok);
    let ts = items.linear.terms;
    assert(items.words.len() == 0 && items.linear.stride_terms.len() == 0 && (ts.len() == 0
        || ts.len() == 1 && ts[0].1 is Param)) by {
        reveal(is_range_count);
        if is_range_count(n, items) && !is_const(items, items.linear.constant) {
            let q = choose|q: int| #[trigger] is_per_gpu_count(n, items, q);
            assert(is_per_gpu_count(n, items, q));
        }
    }
    assert(linear_dims_below(items.linear, 0));
    reveal_with_fuel(sum_words, 1);
}

/// The port has the members that end before the record.
proof fn lemma_stored_members(
    x: NamedUnit,
    n: KeyParts,
    b: Seq<BatchedRequest>,
    p: int,
    at: (int, int),
    y: int,
)
    requires
        unit_checked(x, n) && batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= p < x.contract.inputs.len() && 0 <= first_token_index(b, at.0) + at.1 < x.items(),
        before_record_port(x.contract.inputs[p]) && word_said(x.contract, p),
        first_read(x, p, first_token_index(b, at.0) + at.1) == Some(y),
        stored_counts(x, b, p, at.0, at.1),
        members_defined(x.memory, x.args, x.contract.inputs[p], first_token_index(b, at.0) + at.1),
    ensures
        member_count(x.memory, x.args, x.contract.inputs[p], first_token_index(b, at.0) + at.1)
            == held_members(
            member_block(x.contract.inputs[p].view),
            b[at.0].chain.len() - b[at.0].count - y,
        ),
{
    let (port, i) = (x.contract.inputs[p], first_token_index(b, at.0) + at.1);
    reveal(stored_counts);
    lemma_items_plain(x, n, i);
    assert(affine_pinned(port.members, 1) && member_count(x.memory, x.args, port, i) >= 0) by {
        reveal(pin_eval);
    }
    lemma_word_is_the_count(x.contract, p, x.memory, x.args, i, at.0);
    lemma_held_count(
        member_block(port.view),
        b[at.0].chain.len() - b[at.0].count - y,
        member_count(x.memory, x.args, port, i),
    );
}

/// `lemma_stored_goes_on`, where a member is a position: the operand has every one up to the batch
/// token's own.
proof fn lemma_goes_on_each(
    x: NamedUnit,
    n: KeyParts,
    b: Seq<BatchedRequest>,
    p: int,
    at: (int, int),
    y: int,
    (count, own): (Affine, OwnItems),
)
    requires
        unit_checked(x, n) && batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= p < x.contract.inputs.len() && 0 <= first_token_index(b, at.0) + at.1 < x.items(),
        before_record_port(x.contract.inputs[p]),
        first_read(x, p, first_token_index(b, at.0) + at.1) == Some(y),
        member_block(x.contract.inputs[p].view) == 1,
        stored_counts(x, b, p, at.0, at.1),
        goes_on_from(x.contract, p, count, own) && affine_pinned(count, 1) && affine_pinned(
            own.last,
            1,
        ),
    ensures
        ({
            let (first, old) = (first_token_index(b, at.0), b[at.0].chain.len() - b[at.0].count);
            goes_on_counted(
                x,
                (p, first + at.1),
                (count, own),
                (old + at.1 + 1 - y, first + y - old),
            )
        }),
{
    reveal(goes_on_from);
    let (first, old) = (first_token_index(b, at.0), b[at.0].chain.len() - b[at.0].count);
    let (i, m) = (first + at.1, old + at.1 + 1 - y);
    lemma_up_to_reader(x.contract, x.args, x.memory, p as nat, i);
    assert(count == up_to_token(port_cut(x.contract.inputs[p].view)) && own == up_to_reader());
    assert(carry_eval(x.memory, x.args, x.contract, p as nat, count, i) == Some(m) && carry_eval(
        x.memory,
        x.args,
        x.contract,
        p as nat,
        own.last,
        i,
    ) == Some(i)) by {
        reveal(stored_counts);
        reveal(carry_eval);
        reveal(pin_eval);
    }
    vstd::arithmetic::div_mod::lemma_div_basics(m);
    reveal(goes_on_counted);
}

/// `lemma_stored_goes_on`, where a member is a block: the operand has those that are closed at the
/// batch token.
proof fn lemma_goes_on_blocks(
    x: NamedUnit,
    n: KeyParts,
    b: Seq<BatchedRequest>,
    p: int,
    at: (int, int),
    y: int,
    (count, own): (Affine, OwnItems),
)
    requires
        unit_checked(x, n) && batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= p < x.contract.inputs.len() && 0 <= first_token_index(b, at.0) + at.1 < x.items(),
        before_record_port(x.contract.inputs[p]),
        first_read(x, p, first_token_index(b, at.0) + at.1) == Some(y),
        member_block(x.contract.inputs[p].view) >= 2 && y == 0,
        stored_counts(x, b, p, at.0, at.1),
        goes_on_from(x.contract, p, count, own) && affine_pinned(count, 1) && affine_pinned(
            own.last,
            1,
        ),
    ensures
        ({
            let (first, old) = (first_token_index(b, at.0), b[at.0].chain.len() - b[at.0].count);
            goes_on_counted(
                x,
                (p, first + at.1),
                (count, own),
                (old + at.1 + 1 - y, first + y - old),
            )
        }),
{
    let (first, old) = (first_token_index(b, at.0), b[at.0].chain.len() - b[at.0].count);
    let (i, k, m) = (first + at.1, member_block(x.contract.inputs[p].view), old + at.1 + 1);
    reveal(stored_counts);
    lemma_items_plain(x, n, i);
    lemma_closed_is_the_count(x.contract, p, x.memory, x.args, (count, own), i, at.0);
    lemma_closed_count(k, m, carry_eval(x.memory, x.args, x.contract, p as nat, count, i)->Some_0);
    reveal(goes_on_counted);
}

/// An operand that goes on from the port has a member for each block that ends at the batch token
/// or before it, and the item that ends the last one computed it.
proof fn lemma_stored_goes_on(
    x: NamedUnit,
    n: KeyParts,
    b: Seq<BatchedRequest>,
    p: int,
    at: (int, int),
    y: int,
    (count, own): (Affine, OwnItems),
)
    requires
        unit_checked(x, n) && batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= p < x.contract.inputs.len() && 0 <= first_token_index(b, at.0) + at.1 < x.items(),
        before_record_port(x.contract.inputs[p]),
        first_read(x, p, first_token_index(b, at.0) + at.1) == Some(y),
        member_block(x.contract.inputs[p].view) >= 2 ==> y == 0,
        stored_counts(x, b, p, at.0, at.1),
        goes_on_from(x.contract, p, count, own) && affine_pinned(count, 1) && affine_pinned(
            own.last,
            1,
        ),
    ensures
        ({
            let (first, old) = (first_token_index(b, at.0), b[at.0].chain.len() - b[at.0].count);
            goes_on_counted(
                x,
                (p, first + at.1),
                (count, own),
                (old + at.1 + 1 - y, first + y - old),
            )
        }),
{
    if member_block(x.contract.inputs[p].view) == 1 {
        lemma_goes_on_each(x, n, b, p, at, y, (count, own));
    } else {
        lemma_goes_on_blocks(x, n, b, p, at, y, (count, own));
    }
}

/// The first step that the batch token at position `at.1` of batched request `at.0` reads at such a
/// port behind a window, by what the plan verifier found of its last members.
proof fn lemma_stored_from(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    i: int,
    p: int,
    at: (int, int),
    w: u64,
) -> (y: int)
    requires
        from_token_word(x.binding.inputs[p].index) && x.binding.inputs[p].pin.get() is Some,
        x.contract.inputs[p].pin == x.binding.inputs[p].pin,
        before_record_port(x.contract.inputs[p]) && port_cut(x.contract.inputs[p].view).words.len()
            == 4,
        0 <= at.0 < b.len() && 0 <= at.1 < b[at.0].count <= b[at.0].chain.len(),
        i == first_token_index(b, at.0) + at.1,
        stored_counts(x, b, p, at.0, at.1),
        last_members(x.memory, x.args, x.contract.inputs[p], x.binding.inputs[p], i),
        w >= 1 && x.contract.inputs[p].view.bounds.len() >= 2 && x.contract.inputs[p].view.bounds[1]
            == lin_c(w as int),
    ensures
        ({
            let old = b[at.0].chain.len() - b[at.0].count;
            &&& token_first(x.memory, x.args, x.binding.inputs[p], i) == Some(y)
            &&& y == first_in_window(old + at.1 + 1, Some(w)) && 0 <= y < old + at.1 + 1
        }),
{
    reveal(last_members);
    reveal(stored_counts);
    let (port, t) = (x.contract.inputs[p], x.binding.inputs[p]);
    let y = token_first(x.memory, x.args, t, i)->Some_0;
    assert(first_read(x, p, i) == Some(y));
    assert(members_to_own(port.view, port.members) == up_to_token(port_cut(port.view)));
    assert(count_to_own(x.memory, x.args, port, i) == b[at.0].chain.len() - b[at.0].count + at.1 + 1
        - y) by {
        reveal(pin_eval);
    }
    assert(port.view.bounds[1] == lin_c(w as int));
    y
}

/// One of the steps `c` that a port's members name, one by one.
pub(in crate::session::names) proof fn lemma_step_named(
    x: NamedUnit,
    i: int,
    p: int,
    c: Seq<StepId>,
    j: int,
)
    requires
        members_are(x, i, p, c),
        0 <= j < c.len(),
    ensures
        member_id(x.memory, x.args, x.names, x.binding.inputs[p], i, j) == Some(
            ValueId { step: c[j], node: x.binding.inputs[p].node },
        ),
{
    reveal(members_are);
    assert(member_of(x, p, i, j) == Some(ValueId { step: c[j], node: x.binding.inputs[p].node }));
}

/// **Which steps the port's name says, for the read of the batch token at position `at.1` of
/// batched request `at.0`**, from its first step `y` on.
proof fn lemma_stored_names(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    i: int,
    p: int,
    at: (int, int),
    y: int,
    (window, block): (Option<u64>, u64),
)
    requires
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && names_window(x, p, window, block),
        x.binding.inputs[p].pin.get() matches Some(pin) && pinned_at(x.memory, x.args, pin, i)
            == Some(at.0),
        pin_at(x, p, i, at.0, at.1 + 1),
        member_block(x.contract.inputs[p].view) == block && block >= 1,
        rows_named(x.names, b),
        0 <= at.0 < b.len() && 0 <= y <= at.1 < b[at.0].chain.len() && b[at.0].wf(),
        first_read(x, p, i) == Some(y),
    ensures
        members_are(x, i, p, read_steps(b[at.0].chain, y, block as int, at.1 + 1 - y)),
{
    let (c, k) = (b[at.0].chain, block as int);
    let steps = read_steps(c, y, k, at.1 + 1 - y);
    vstd::arithmetic::div_mod::lemma_div_basics(at.1 + 1 - y);
    if window is Some {
        lemma_last_members(x, b, i, p, at, y);
        assert(steps =~= c.subrange(y, at.1 + 1)) by {
            assert forall|j: int| 0 <= j < at.1 + 1 - y implies closing_place(1, j) == j by {}
        }
    } else {
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(at.1 + 1, k);
        lemma_ends_members(x, b, (i, p), at, k, steps);
    }
}

/// **Item `i` is batch token `at.1` of batched request `at.0`, and the port has there the request's
/// positions from before the record.** `read`: the window and the block of the port's reach.
pub(super) proof fn lemma_stored_at(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    read: (Option<u64>, u64),
) -> (at: (int, int))
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len(),
        keyed(x, n, p, PortReach::BeforeRecord { window: read.0, block: read.1 }),
    ensures
        ({
            let b = rec.kind->Tokens_0.den();
            &&& rec.kind->Tokens_0.wf() && rows_named(x.names, b)
            &&& 0 <= at.0 < b.len() && 0 <= at.1 < b[at.0].count <= b[at.0].chain.len()
            &&& b[at.0].wf() && first_token_index(b, at.0) + at.1 == i
            &&& before_record_at(
                x,
                b,
                p,
                at.0,
                at.1,
                first_in_window(b[at.0].chain.len() - b[at.0].count + at.1 + 1, read.0),
            )
        }),
{
    let bt = rec.kind->Tokens_0;
    let b = bt.den();
    assert(x.step(i) is Some);
    let own = lemma_item_key(x, i);
    lemma_tokens_named(rec.sub, rec.record, bt, rec.prev);
    bt.lemma_batch();
    lemma_row_item(x, i, own);
    lemma_rows_named(x.names, b, own);
    lemma_batch_token_in(b, StepId(0), i);
    let (s, r) = lemma_token_at(b, b.len() as int, i);
    assert(b[s].wf());
    assert(b[s].count <= b[s].chain.len()) by {
        reveal(BatchedRequest::wf);
    }
    let old = b[s].chain.len() - b[s].count;
    lemma_range_key(x.binding.item_group, x.binding.item_index);
    lemma_not_of_group(x, p);
    assert(batched_request_pinned(x, b, p, s, r)) by {
        reveal(pins_held);
    }
    assert(stored_counts(x, b, p, s, r));
    assert(members_defined(x.memory, x.args, x.contract.inputs[p], i) && last_members(
        x.memory,
        x.args,
        x.contract.inputs[p],
        x.binding.inputs[p],
        i,
    ));
    lemma_given_checked(x, rec, n);
    let y = match read.0 {
        Some(w) => lemma_stored_from(x, b, i, p, (s, r), w),
        None => 0,
    };
    assert(first_read(x, p, i) == Some(y));
    lemma_stored_names(x, b, i, p, (s, old + r), y, read);
    lemma_stored_members(x, n, b, p, (s, r), y);
    assert forall|count: Affine, own: OwnItems| #[trigger]
        goes_on_from(x.contract, p, count, own) && affine_pinned(count, 1) && affine_pinned(
            own.last,
            1,
        ) implies goes_on_counted(
        x,
        (p, i),
        (count, own),
        (old + r + 1 - y, first_token_index(b, s) + y - old),
    ) by {
        lemma_stored_goes_on(x, n, b, p, (s, r), y, (count, own));
    }
    reveal(before_record_at);
    (s, r)
}

/// A port with the positions from before the record is of no other kind: it has neither the step
/// before a piece nor a whole group.
proof fn lemma_not_of_group(x: NamedUnit, p: int)
    requires
        before_record_port(x.contract.inputs[p]),
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))),
    ensures
        !of_group(x, p) && !of_piece(x, p),
{
}

/// The key of member `ipj.2` of such a port `ipj.1`: that position of the item's request.
pub(super) proof fn lemma_stored_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    ipj: (int, int, int),
    read: (Option<u64>, u64),
) -> (k: ItemKey)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= ipj.0 < x.items() && 0 <= ipj.1 < x.contract.inputs.len() && 0 <= ipj.2 < count_of(
            x,
            ipj.1,
            ipj.0,
        ),
        keyed(x, n, ipj.1, PortReach::BeforeRecord { window: read.0, block: read.1 }),
    ensures
        member_key(x, ipj.1, ipj.0, ipj.2, k),
        k.group >= 0,
{
    let (b, (i, p, j)) = (rec.kind->Tokens_0.den(), ipj);
    let (s, r) = lemma_stored_at(x, rec, n, i, p, read);
    let old = b[s].chain.len() - b[s].count;
    let (y, k) = (first_in_window(old + r + 1, read.0), member_block(x.contract.inputs[p].view));
    let c = read_steps(b[s].chain, y, k, old + r + 1 - y);
    reveal(before_record_at);
    let at = y + closing_place(k, j);
    lemma_held_in_read(k, old - y, old + r + 1 - y, j);
    lemma_step_named(x, i, p, c, j);
    let key = ItemKey { group: s, index: at };
    lemma_position_names_step(b, StepId(0), s, at);
    lemma_rows_named(x.names, b, key);
    key
}

} // verus!
