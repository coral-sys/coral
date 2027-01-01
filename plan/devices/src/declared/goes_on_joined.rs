//! **What a joined contract says of a port that goes on is true** ([`lemma_joined_goes_on`]).
//! `joined` writes an operand into the contract that the plan runs, and `lemma_goes_on` says what
//! lies in memory where a port goes on. Here the two are one sentence: the operand that stands in
//! the plan's contract, with the port, the node and the count that it names, is the one whose bytes
//! `goes_on_true` speaks of, and the facts that this needs are those that the contract asks for.
//!
//! It holds for a join of any number of parts, since a part behind only adds ([`starts_with`]).
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_check::lemma_named;
#[cfg(verus_keep_ghost)]
use super::goes_on_true::*;
#[cfg(verus_keep_ghost)]
use super::joined::*;
#[cfg(verus_keep_ghost)]
use super::joining_next::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// **Operand `x` of contract `c` is port `q`, cut, and what output `o` of `a` stores behind it**:
/// - the port that it names is one of `c`, and it is the port `q` of `k` with the rows from before
///   the step alone;
/// - the node that it names is the source of `o`, a node of `a`, and the first nodes of `c` are
///   those of `a`, so the number means one node in both;
/// - its count is the count of `q`, and its items are those that `own_of` names: up to the reader,
///   or those that end a block.
pub(super) open spec fn names_own_rows(
    (a, k): (KernelContract, KernelContract),
    o: int,
    q: Port,
    c: KernelContract,
    x: Operand,
) -> bool {
    x matches Operand::Extended { init, body, count, own } && {
        &&& init < c.inputs.len() && c.inputs[init as int] == before(k, q)
        &&& a.outputs[o].source == Operand::Body(body) && body < a.body.len()
        &&& a.body.len() <= c.body.len() && c.body.take(a.body.len() as int) == a.body
        &&& count == q.members && own == own_of(rows_of(k, q))
    }
}

/// **Its bytes are as it says, wherever `c`'s own facts hold**: for every memory at the unit's
/// entry, all arguments, and every item of `c` that has a request in `q`, the core reads the count
/// of the operand as the members that `q` has, the port that it names has no more of them, and the
/// members are what `goes_on_true` says, whose last item the core reads as the operand's.
pub(super) open spec fn own_rows_hold(
    (a, k): (KernelContract, KernelContract),
    o: int,
    q: Port,
    c: KernelContract,
    x: Operand,
) -> bool {
    x matches Operand::Extended { init, body: _, count, own } && forall|m: Mem, args: Args, t: int|
        ints_hold(c.events[0].int_pre, m, args) && 0 <= t < item_count(m, args, c) && (
        q.pin.get() matches Some(pin) && pinned_at(m, args, pin, t) is Some)
            ==> #[trigger] goes_on_true(m, args, a, o, (q, rows_of(k, q)), t) && carry_eval(
            m,
            args,
            c,
            init,
            count,
            t,
        ) == Some(member_count(m, args, q, t)) && 0 <= member_count(
            m,
            args,
            c.inputs[init as int],
            t,
        ) <= member_count(m, args, q, t) && carry_eval(m, args, c, init, own.last, t) == last_item(
            m,
            args,
            q,
            rows_of(k, q),
            t,
        )
}

/// Operand `i` of node `b` of part `n` of `ks`, `x`, in the contract `c`. If it is a port that goes
/// on with what the parts before store, `c` has it as an operand that names these rows, and that
/// is true of the bytes. If it is anything else, `c` has no `Extended` there.
pub(super) open spec fn operand_true(
    ks: Seq<KernelContract>,
    c: KernelContract,
    at: (int, int, int),
    x: Operand,
) -> bool {
    let (n, b, i) = at;
    let (a, k) = (one_of(ks, n as nat)->Some_0, ks[n]);
    let y = c.body[a.body.len() + b].args[i];
    &&& one_of(ks, n as nat) is Some && a.body.len() + b < c.body.len()
    &&& match own_output(a, k, x) {
        Some((o, q)) => names_own_rows((a, k), o, q, c, y) && own_rows_hold((a, k), o, q, c, y),
        None => !(y is Extended),
    }
}

/// The port that operand `x` of `k` is, and the output of `a` with which it goes on, if it does.
pub(super) open spec fn own_output(a: KernelContract, k: KernelContract, x: Operand) -> Option<
    (int, Port),
> {
    match x {
        Operand::Input(p) => match behind_own(a, k, k.inputs[p as int]) {
            Some(o) => Some((o, k.inputs[p as int])),
            None => None,
        },
        _ => None,
    }
}

/// An output of `k` that stores a value of the body stores one of its own nodes. `may_join` asks it
/// of each part behind another; of the first part `check_joined` asks it.
pub(super) open spec fn sources_own(k: KernelContract) -> bool {
    forall|o: int|
        0 <= o < k.outputs.len() ==> ((#[trigger] k.outputs[o]).source matches Operand::Body(b)
            ==> b < k.body.len())
}

/// Each operand of each part behind the first is so.
pub(super) open spec fn operands_true(ks: Seq<KernelContract>, c: KernelContract) -> bool {
    forall|n: int, b: int, i: int|
        1 <= n < ks.len() && 0 <= b < ks[n].body.len() && 0 <= i < ks[n].body[b].args.len()
            ==> operand_true(ks, c, (n, b, i), #[trigger] ks[n].body[b].args[i])
}

// ---------------------------------------------------------------- A part behind only adds
/// `c` has the ports, the nodes and the facts of `j` in front of its own, and the same items.
spec fn starts_with(c: KernelContract, j: KernelContract) -> bool {
    &&& c.items == j.items
    &&& j.inputs.len() <= c.inputs.len() && forall|p: int|
        0 <= p < j.inputs.len() ==> #[trigger] c.inputs[p] == j.inputs[p]
    &&& j.body.len() <= c.body.len() && forall|n: int|
        0 <= n < j.body.len() ==> #[trigger] c.body[n] == j.body[n]
    &&& event(j).int_pre.len() <= event(c).int_pre.len() && forall|f: int|
        0 <= f < event(j).int_pre.len() ==> #[trigger] event(c).int_pre[f] == event(j).int_pre[f]
}

proof fn lemma_behind_starts(a: KernelContract, k: KernelContract)
    ensures
        starts_with(behind(a, k), a),
{
    assert(event(behind(a, k)).int_pre == event(a).int_pre + kept_asks(a, k));
}

/// More parts start with fewer, and part `n` of them stands behind those before it.
proof fn lemma_parts_start(ks: Seq<KernelContract>, n: nat, all: nat)
    requires
        1 <= n <= all <= ks.len() && one_of(ks, all) is Some,
    ensures
        one_of(ks, n) is Some && starts_with(one_of(ks, all)->Some_0, one_of(ks, n)->Some_0),
    decreases all,
{
    if n < all {
        let last = (all - 1) as nat;
        assert(one_of(ks, last) is Some);
        lemma_behind_starts(one_of(ks, last)->Some_0, ks[last as int]);
        lemma_parts_start(ks, n, last);
    }
}

/// What an operand of `k` is behind `a`, if it is no port that goes on: never one with more
/// members.
proof fn lemma_not_extended(a: KernelContract, k: KernelContract, x: Operand)
    requires
        operand_in(a, k, x) && own_output(a, k, x) is None,
    ensures
        !(operand(a, k, x) is Extended),
{
    if let Operand::Input(p) = x {
        lemma_handed_by(a, k.inputs[p as int], a.outputs.len());
    }
}

proof fn lemma_behind_sources(a: KernelContract, k: KernelContract)
    requires
        may_join(a, k) && sources_own(a),
    ensures
        sources_own(behind(a, k)),
{
    let j = behind(a, k);
    assert forall|o: int| 0 <= o < j.outputs.len() implies ((
    #[trigger] j.outputs[o]).source matches Operand::Body(b) ==> b < j.body.len()) by {
        if o < a.outputs.len() {
            assert(j.outputs[o] == a.outputs[o]);
        } else {
            let x = k.outputs[o - a.outputs.len()].source;
            assert(source_in(a, k, x));
            assert(j.outputs[o].source == operand(a, k, x));
            if let Operand::Input(p) = x {
                let q = k.inputs[p as int];
                lemma_handed_by(a, q, a.outputs.len());
                if let Some(h) = handed_by(a, q, a.outputs.len()) {
                    assert(a.outputs[h].source matches Operand::Body(b) ==> b < a.body.len());
                }
            }
        }
    }
}

proof fn lemma_parts_sources(ks: Seq<KernelContract>, n: nat)
    requires
        1 <= n <= ks.len() && one_of(ks, n) is Some && sources_own(ks[0]),
    ensures
        sources_own(one_of(ks, n)->Some_0),
    decreases n,
{
    if n > 1 {
        let last = (n - 1) as nat;
        assert(one_of(ks, last) is Some);
        lemma_parts_sources(ks, last);
        lemma_behind_sources(one_of(ks, last)->Some_0, ks[last as int]);
    }
}

/// The ports that still read memory, of fewer ports and of more.
proof fn lemma_from_memory_starts(a: KernelContract, k: KernelContract, p: nat, n: nat)
    requires
        p <= n <= k.inputs.len(),
    ensures
        from_memory(a, k, p).len() <= from_memory(a, k, n).len(),
        forall|i: int|
            0 <= i < from_memory(a, k, p).len() ==> #[trigger] from_memory(a, k, n)[i]
                == from_memory(a, k, p)[i],
    decreases n,
{
    if p < n {
        lemma_from_memory_starts(a, k, p, (n - 1) as nat);
        lemma_from_memory_more(a, k, (n - 1) as nat);
    }
}

/// A port that goes on, in the join of two: the operand and the port that it names.
proof fn lemma_pair(a: KernelContract, k: KernelContract, p: nat, o: int)
    requires
        p < k.inputs.len() && behind_own(a, k, k.inputs[p as int]) == Some(o),
    ensures
        ({
            let init = a.inputs.len() + from_memory(a, k, p).len();
            let q = k.inputs[p as int];
            &&& init < behind(a, k).inputs.len() && behind(a, k).inputs[init as int] == before(k, q)
            &&& 0 <= o < a.outputs.len() && a.outputs[o].source is Body && goes_on(a, k, o, q)
            &&& taken(a, k, p as int) == Operand::Extended {
                init,
                body: a.outputs[o].source->Body_0,
                count: q.members,
                own: own_of(rows_of(k, q)),
            }
        }),
{
    let q = k.inputs[p as int];
    lemma_named(a, k, q, a.outputs.len());
    lemma_behind_own(a, k, q);
    lemma_from_memory_more(a, k, p);
    lemma_from_memory_starts(a, k, p + 1, k.inputs.len());
    let at = from_memory(a, k, p).len() as int;
    assert(from_memory(a, k, p + 1)[at] == before(k, q));
    assert(from_memory(a, k, k.inputs.len())[at] == before(k, q));
}

// ---------------------------------------------------------------- Its bytes
/// Facts of a contract hold for one that it starts with.
proof fn lemma_fewer_hold(c: KernelContract, j: KernelContract, m: Mem, args: Args)
    requires
        starts_with(c, j) && ints_hold(event(c).int_pre, m, args),
    ensures
        ints_hold(event(j).int_pre, m, args),
{
    let (all, own) = (event(c).int_pre, event(j).int_pre);
    assert forall|f: int| 0 <= f < own.len() implies !(own[f] is Stores) && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] own[f],
        IMap::empty(),
    ) by {
        assert(all[f] == own[f]);
    }
}

/// [`own_rows_hold`] in one memory, for the arguments `args` and item `t`.
proof fn lemma_own_row_holds(
    a: KernelContract,
    k: KernelContract,
    (o, q): (int, Port),
    c: KernelContract,
    init: nat,
    (m, args, t): (Mem, Args, int),
)
    requires
        may_join(a, k) && goes_on(a, k, o, q),
        starts_with(c, behind(a, k)) && init < c.inputs.len() && c.inputs[init as int] == before(
            k,
            q,
        ),
        ints_hold(event(c).int_pre, m, args) && 0 <= t < item_count(m, args, c),
        q.pin.get() matches Some(pin) && pinned_at(m, args, pin, t) is Some,
    ensures
        goes_on_true(m, args, a, o, (q, rows_of(k, q)), t),
        carry_eval(m, args, c, init, q.members, t) == Some(member_count(m, args, q, t)),
        0 <= member_count(m, args, c.inputs[init as int], t) <= member_count(m, args, q, t),
        carry_eval(m, args, c, init, own_of(rows_of(k, q)).last, t) == last_item(
            m,
            args,
            q,
            rows_of(k, q),
            t,
        ),
{
    let r = pinned_at(m, args, q.pin.get()->Some_0, t)->Some_0;
    lemma_fewer_hold(c, behind(a, k), m, args);
    assert(c.items == k.items);
    lemma_goes_on(m, args, a, k, o, q, (t, r));
    lemma_counted(m, args, a, o, (q, rows_of(k, q)), t);
    reveal(carry_eval);
}

proof fn lemma_own_rows_hold(
    a: KernelContract,
    k: KernelContract,
    o: int,
    q: Port,
    c: KernelContract,
    x: Operand,
)
    requires
        may_join(a, k) && goes_on(a, k, o, q),
        starts_with(c, behind(a, k)) && names_own_rows((a, k), o, q, c, x),
    ensures
        own_rows_hold((a, k), o, q, c, x),
{
    let (init, count, own) = (x->Extended_init, x->Extended_count, x->Extended_own);
    let y = rows_of(k, q);
    assert forall|m: Mem, args: Args, t: int|
        ints_hold(c.events[0].int_pre, m, args) && 0 <= t < item_count(m, args, c) && (
        q.pin.get() matches Some(pin) && pinned_at(
            m,
            args,
            pin,
            t,
        ) is Some) implies #[trigger] goes_on_true(m, args, a, o, (q, y), t) && carry_eval(
        m,
        args,
        c,
        init,
        count,
        t,
    ) == Some(member_count(m, args, q, t)) && 0 <= member_count(m, args, c.inputs[init as int], t)
        <= member_count(m, args, q, t) && carry_eval(m, args, c, init, own.last, t) == last_item(
        m,
        args,
        q,
        y,
        t,
    ) by {
        lemma_own_row_holds(a, k, (o, q), c, init, (m, args, t));
    }
}

// ---------------------------------------------------------------- Where it stands
/// Part `n` stands in the contract of all parts as it does behind the parts before it.
proof fn lemma_part_in_join(ks: Seq<KernelContract>, buffers: nat, c: KernelContract, n: nat)
    requires
        joined(ks, buffers) matches Some(j) && c == with_code(
            j,
            c.events[0].launches[0].kernel,
            c.events[0].launches[0].digest,
        ),
        1 <= n < ks.len(),
    ensures
        one_of(ks, n) matches Some(a) && may_join(a, ks[n as int]) && starts_with(
            c,
            behind(a, ks[n as int]),
        ),
{
    lemma_parts_start(ks, n, ks.len());
    lemma_parts_start(ks, n + 1, ks.len());
    let a = one_of(ks, n)->Some_0;
    assert(may_join(a, ks[n as int]) && one_of(ks, n + 1) == Some(behind(a, ks[n as int])));
}

/// Operand `i` of node `b` of `k`, in a contract that starts with `k` behind `a`.
proof fn lemma_operand_at(a: KernelContract, k: KernelContract, c: KernelContract, b: int, i: int)
    requires
        may_join(a, k) && starts_with(c, behind(a, k)),
        0 <= b < k.body.len() && 0 <= i < k.body[b].args.len(),
    ensures
        a.body.len() + b < c.body.len() && operand_in(a, k, k.body[b].args[i]),
        c.body[a.body.len() + b].args[i] == operand(a, k, k.body[b].args[i]),
{
    let at = a.body.len() + b;
    assert(c.body[at] == behind(a, k).body[at]);
    assert(operand_in(a, k, k.body[b].args[i]));
}

/// The operand of a port that goes on names its rows.
proof fn lemma_names(
    a: KernelContract,
    k: KernelContract,
    p: nat,
    o: int,
    c: KernelContract,
    y: Operand,
)
    requires
        starts_with(c, behind(a, k)) && sources_own(a),
        p < k.inputs.len() && behind_own(a, k, k.inputs[p as int]) == Some(o),
        y == taken(a, k, p as int),
    ensures
        names_own_rows((a, k), o, k.inputs[p as int], c, y) && goes_on(a, k, o, k.inputs[p as int]),
{
    lemma_pair(a, k, p, o);
    lemma_behind_starts(a, k);
    assert(a.outputs[o].source matches Operand::Body(d) ==> d < a.body.len());
    let init = y->Extended_init as int;
    assert(c.inputs[init] == behind(a, k).inputs[init]);
    assert forall|n: int| 0 <= n < a.body.len() implies #[trigger] c.body[n] == a.body[n] by {
        assert(c.body[n] == behind(a, k).body[n]);
    }
    assert(c.body.take(a.body.len() as int) =~= a.body);
}

// ---------------------------------------------------------------- The theorem
/// **The operand that `joined` writes for a port that goes on names the rows that `lemma_goes_on`
/// speaks of, and says what is true of them; and no other operand of a part becomes one of several
/// items.** `c` is the join of the parts `ks`, as many as they are, with the code of its program:
/// the contract that the plan runs. The operand is number `at.2` of node `at.1` of part `at.0`, and
/// `a` in the statement is the parts before that one as one contract.
///
/// **What it is for**: the operand that stands in the contract is the one whose rows and places in
/// memory were shown. It is no proof that the join is right in its values: the plan's check holds
/// the joined contract itself against the graph, and nothing rests on a run of the parts alone.
///
/// What it does not say:
/// - It speaks of forms and of bytes. That the tensors of the operand (the core's `extended_vals`)
///   are those that the part would read after the parts before it ran is one step more: it takes
///   that a kernel stores what its body computed (`output_stored`), and the codec.
/// - It speaks of the items that have a request in the port, as `lemma_goes_on` does.
/// - The first part is taken as it is; an operand of several items there is refused by the check
///   (`begin`), not here.
pub(super) proof fn lemma_joined_goes_on(
    ks: Seq<KernelContract>,
    buffers: nat,
    c: KernelContract,
    at: (int, int, int),
)
    requires
        joined(ks, buffers) matches Some(j) && c == with_code(
            j,
            c.events[0].launches[0].kernel,
            c.events[0].launches[0].digest,
        ),
        sources_own(ks[0]),
        1 <= at.0 < ks.len() && 0 <= at.1 < ks[at.0].body.len(),
        0 <= at.2 < ks[at.0].body[at.1].args.len(),
    ensures
        operand_true(ks, c, at, ks[at.0].body[at.1].args[at.2]),
{
    let (n, b, i) = at;
    let (k, x) = (ks[n], ks[n].body[b].args[i]);
    lemma_part_in_join(ks, buffers, c, n as nat);
    let a = one_of(ks, n as nat)->Some_0;
    lemma_parts_sources(ks, n as nat);
    lemma_operand_at(a, k, c, b, i);
    match own_output(a, k, x) {
        Some((o, q)) => {
            let y = c.body[a.body.len() + b].args[i];
            lemma_names(a, k, x->Input_0, o, c, y);
            lemma_own_rows_hold(a, k, o, q, c, y);
        },
        None => lemma_not_extended(a, k, x),
    }
}

/// [`lemma_joined_goes_on`], for every operand of every part.
pub(super) proof fn lemma_operands_true(ks: Seq<KernelContract>, buffers: nat, c: KernelContract)
    requires
        joined(ks, buffers) matches Some(j) && c == with_code(
            j,
            c.events[0].launches[0].kernel,
            c.events[0].launches[0].digest,
        ),
        sources_own(ks[0]),
    ensures
        operands_true(ks, c),
{
    assert forall|n: int, b: int, i: int|
        1 <= n < ks.len() && 0 <= b < ks[n].body.len() && 0 <= i
            < ks[n].body[b].args.len() implies operand_true(
        ks,
        c,
        (n, b, i),
        #[trigger] ks[n].body[b].args[i],
    ) by {
        lemma_joined_goes_on(ks, buffers, c, (n, b, i));
    }
}

} // verus!
