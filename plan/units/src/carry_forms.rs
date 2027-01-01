//! An operand that takes values of other items, in the one form of its kind that a unit may have.
//! `Operand::Carry` reads the item before it: **an item goes on where it is not the first token of
//! its request's piece.** `Operand::Extended` reads a port and then the items up to its own: **the
//! port has what the request had before its piece, and the operand counts on from there to the item
//! itself.**
//!
//! A piece is the batch tokens that one unit runs of a request. Port `init` has what the request
//! had before the piece, and its pin says whose token an item is: `T[r] <= t < T[r + 1]`, for the
//! table `T` of the first tokens. The operand's term `cont` is the pin's own first guard less one,
//! `t - T[r] - 1` (`goes_on`). It is negative at the piece's first token alone, which starts from
//! the port; every other token goes on from the token before it.
//!
//! **What this form gives with no further check.** Where the pin fixes an item's request, its first
//! guard has a value, so `cont` has one (`lemma_carry_defined`). `cont` loads the words that the
//! pin loads, and a port that passes keeps those from every write of the unit
//! (`lemma_carry_quiet`).
//!
//! What it does not say: that the item before is the step before in the request's chain, or that
//! the port has the state before the piece. Those are the names' to say: the key rule holds the
//! port to the one key that names that state (`key_forms::PortReach::Piece`).
//!
//! An operand whose port has no pin is refused, and so is any other term, such as one over a table
//! that is not the pin's.
//!
//! **An extended operand.** Its port has the positions from before the record
//! (`before_record::before_record_port`), its own members stand as far apart as a member of the
//! port is long (`before_record::member_block`), and its two terms read the item and the pinned
//! coordinate alone. That is its form. That the terms are the right sums over the port's tables,
//! that they have a value at every item and that the unit writes none of their words is
//! `own_terms::own_terms_ok`. That `body` comes before the reader is `bind_graph`'s rule.
use crate::find_points::check_pinned;
use crate::before_record::*;
use crate::key_forms::*;
use crate::paged_read::*;
use crate::unit_sound::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// `t - T[r] - 1`, for a pin whose first guard is `t - T[r]`: not negative from the second token of
/// the request's piece on.
#[verifier::opaque]
pub open spec fn goes_on(pin: Pin) -> Affine {
    let first = pin.guards[0];
    Affine {
        linear: Linear { constant: first.linear.constant - 1, ..first.linear },
        words: first.words,
    }
}

/// Operand `o`, if it takes values of other items, goes on by the pin of the port it starts from:
/// from the item before it, or from the port's members to its own value.
#[verifier::opaque]
pub open spec fn carry_ok(k: KernelContract, o: Operand) -> bool {
    match o {
        Operand::Carry { init, body: _, cont } => {
            &&& init < k.inputs.len()
            &&& k.inputs[init as int].pin.get() matches Some(pin) && pin.guards.len() >= 1 && cont
                == goes_on(pin)
            &&& affine_pinned(cont, 1)
        },
        Operand::Extended { init, body: _, count, own } => {
            &&& init < k.inputs.len()
            &&& before_record_port(k.inputs[init as int])
            &&& own.every == member_block(k.inputs[init as int].view)
            &&& affine_pinned(count, 1) && affine_pinned(own.last, 1)
        },
        Operand::Input(_) | Operand::Body(_) => true,
    }
}

/// Every operand of the contract's body does.
#[verifier::opaque]
pub open spec fn carries_ok(k: KernelContract) -> bool {
    forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> carry_ok(k, k.body[bi].args[a])
}

// ---------------------------------------------------------------- What the form gives
/// Where the pin's guards hold, the term has a value: one less than the first guard's.
proof fn lemma_goes_on_value(m: Mem, args: Args, pin: Pin, pt: Point)
    requires
        pin.guards.len() >= 1,
    ensures
        guards_hold(m, args, pt, pin.guards) ==> eval_affine(m, args, pt, goes_on(pin)) is Some,
{
    reveal(goes_on);
    if guards_hold(m, args, pt, pin.guards) {
        assert(eval_affine(m, args, pt, pin.guards[0]) is Some);
    }
}

/// The term's words are the first guard's.
proof fn lemma_goes_on_words(args: Args, pin: Pin, pt: Point, x: Addr)
    requires
        pin.guards.len() >= 1,
    ensures
        affine_reads(args, pt, goes_on(pin)).contains(x) ==> guards_reads(
            args,
            pt,
            pin.guards,
        ).contains(x),
{
    reveal(goes_on);
    if affine_reads(args, pt, goes_on(pin)).contains(x) {
        let k = choose|k: int|
            0 <= k < goes_on(pin).words.len() && #[trigger] word_bytes(
                args,
                pt,
                goes_on(pin).words[k].1,
            ).contains(x);
        assert(word_bytes(args, pt, pin.guards[0].words[k].1).contains(x));
        assert(affine_reads(args, pt, pin.guards[0]).contains(x));
    }
}

/// **The term has a value at every item**: the port's member count has one there, so the pin fixes
/// the item's request. Of an operand that goes on with the step's own rows `own_terms` says it.
pub proof fn lemma_carry_defined(h: Here, bi: int, a: int, i: int)
    requires
        carries_ok(h.k),
        0 <= bi < h.k.body.len() && 0 <= a < h.k.body[bi].args.len(),
        !(h.k.body[bi].args[a] is Extended),
        forall|p: int|
            0 <= p < h.k.inputs.len() ==> #[trigger] members_defined(h.m, h.args, h.k.inputs[p], i),
    ensures
        operand_defined(h.m, h.args, h.k, h.k.body[bi].args[a], i),
{
    reveal(carries_ok);
    let o = h.k.body[bi].args[a];
    assert(carry_ok(h.k, o));
    reveal(carry_ok);
    reveal(carry_eval);
    if let Operand::Carry { init, body: _, cont } = o {
        let port = h.k.inputs[init as int];
        let pin = port.pin.get()->Some_0;
        assert(members_defined(h.m, h.args, port, i));
        reveal(pin_eval);
        assert(seq![i][0] == i);
        assert(pinned_at(h.m, h.args, pin, i) is Some);
        let q = pinned_at(h.m, h.args, pin, i)->Some_0;
        lemma_pinned_at(h.m, h.args, pin, i, q);
        lemma_goes_on_value(h.m, h.args, pin, pin_point(i, 0, q));
        assert(pin_hit(h.m, h.args, pin, i, q));
    }
}

/// **The term loads no word that `z` has**, if the words of every port's member count are outside
/// `z`: they include the pin's. Of an operand that goes on with the step's own rows `own_terms`
/// says it.
pub proof fn lemma_carry_quiet(h: Here, bi: int, a: int, i: int, z: ISet<Addr>)
    requires
        carries_ok(h.k),
        0 <= bi < h.k.body.len() && 0 <= a < h.k.body[bi].args.len(),
        !(h.k.body[bi].args[a] is Extended),
        forall|p: int|
            0 <= p < h.k.inputs.len() ==> (#[trigger] pin_reads(
                h.args,
                h.k.inputs[p].pin,
                i,
                h.k.inputs[p].members,
            )).disjoint(z),
    ensures
        operand_words(h.args, h.k, h.k.body[bi].args[a], i).disjoint(z),
{
    reveal(operand_words);
    reveal(carries_ok);
    let o = h.k.body[bi].args[a];
    assert(carry_ok(h.k, o));
    reveal(carry_ok);
    if let Operand::Carry { init, body: _, cont } = o {
        let port = h.k.inputs[init as int];
        let pin = port.pin.get()->Some_0;
        let kept = pin_reads(h.args, port.pin, i, port.members);
        assert(kept.disjoint(z));
        assert forall|x: Addr| #[trigger]
            pin_reads(h.args, port.pin, i, cont).contains(x) implies !z.contains(x) by {
            let q = choose|q: int|
                0 <= q < pin_count(h.args, pin) && (#[trigger] guards_reads(
                    h.args,
                    pin_point(i, 0, q),
                    pin.guards,
                ).contains(x) || affine_reads(h.args, pin_point(i, 0, q), cont).contains(x));
            lemma_goes_on_words(h.args, pin, pin_point(i, 0, q), x);
            assert(guards_reads(h.args, pin_point(i, 0, q), pin.guards).contains(x));
            assert(kept.contains(x));
        }
    }
}

// ---------------------------------------------------------------- Executable
/// `cont` is `t - T[r] - 1` for the table `T` of the pin's first guard, `t - T[r]`.
fn check_carry_condition(pin: &PinData, cont: &AffineData) -> (r: bool)
    ensures
        r ==> pin.guards@.len() >= 1 && cont.den() == goes_on(pin.den()) && affine_pinned(
            cont.den(),
            1,
        ),
{
    if pin.guards.is_empty() || pin.guards[0].words.len() != 1 {
        return false;
    }
    let first = &pin.guards[0];
    let w = &first.words[0].1;
    let b = TableAt { buf: w.buffer.0, at: w.index.constant };
    let ok = token_guard_is(first, 1, 0, b, 0) && token_guard_is(cont, 1, -1, b, 0);
    proof {
        if ok {
            reveal(goes_on);
            reveal(affine_pinned);
            reveal(linear_pinned);
            assert(pin.den().guards[0] == first.den());
            assert(goes_on(pin.den()).linear =~= dims_lin(-1, seq![(1, 0)]));
        }
    }
    ok
}

/// `carry_ok`, soundly.
pub fn check_carry(k: &ContractData, o: &OperandData) -> (r: bool)
    ensures
        r ==> carry_ok(k.den(), o.den()),
{
    match o {
        OperandData::Carry { init, body: _, cont } => {
            if *init >= k.inputs.len() as u64 {
                return false;
            }
            proof {
                reveal(ContractData::den);
                reveal(carry_ok);
                assert(k.den().inputs[*init as int] == k.inputs@[*init as int].den());
            }
            match &k.inputs[*init as usize].pin {
                Some(pin) => {
                    proof {
                        lemma_pinned(pin.den());
                    }
                    check_carry_condition(pin, cont)
                },
                None => false,
            }
        },
        OperandData::Extended { init, body: _, count, own } => {
            if *init >= k.inputs.len() as u64 {
                return false;
            }
            proof {
                reveal(ContractData::den);
                reveal(carry_ok);
                assert(k.den().inputs[*init as int] == k.inputs@[*init as int].den());
            }
            let port = &k.inputs[*init as usize];
            proof {
                reveal(ViewData::den);
            }
            check_before_record_port(port) && own.every as i128 == -(
            port.view.guards[2].linear.constant as i128) && check_pinned(count, 1) && check_pinned(
                &own.last,
                1,
            )
        },
        OperandData::Input(_) | OperandData::Body(_) => {
            proof {
                reveal(carry_ok);
            }
            true
        },
    }
}

/// The first operand that does not have the form of its kind, as body node and place: none is
/// `carries_ok`. Linear in the body's operands.
pub fn find_carry_unfit(k: &ContractData, steps: &mut u64) -> (r: Option<(usize, usize)>)
    ensures
        r is None ==> carries_ok(k.den()),
        r matches Some(at) ==> at.0 < k.body@.len() && at.1 < k.body@[at.0 as int].args@.len(),
{
    proof {
        reveal(ContractData::den);
        reveal(carries_ok);
    }
    let ghost dk = k.den();
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len() == dk.body.len(),
            dk == k.den(),
            forall|x: int| 0 <= x < k.body@.len() ==> #[trigger] dk.body[x] == k.body@[x].den(),
            forall|x: int, a: int|
                #![trigger dk.body[x].args[a]]
                0 <= x < bi && 0 <= a < dk.body[x].args.len() ==> carry_ok(dk, dk.body[x].args[a]),
        decreases k.body@.len() - bi,
    {
        let args = &k.body[bi].args;
        assert(dk.body[bi as int] == k.body@[bi as int].den());
        let mut a: usize = 0;
        while a < args.len()
            invariant
                a <= args@.len() == dk.body[bi as int].args.len(),
                bi < k.body@.len(),
                *args == k.body@[bi as int].args,
                dk == k.den(),
                forall|y: int|
                    0 <= y < args@.len() ==> #[trigger] dk.body[bi as int].args[y]
                        == args@[y].den(),
                forall|y: int| 0 <= y < a ==> carry_ok(dk, #[trigger] dk.body[bi as int].args[y]),
            decreases args@.len() - a,
        {
            *steps = steps.saturating_add(1);
            assert(dk.body[bi as int].args[a as int] == args@[a as int].den());
            if !check_carry(k, &args[a]) {
                return Some((bi, a));
            }
            a += 1;
        }
        bi += 1;
    }
    None
}

} // verus!
