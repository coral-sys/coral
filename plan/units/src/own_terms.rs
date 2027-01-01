//! **The terms of an operand that goes on with the step's own rows** (`Operand::Extended`): how
//! many members it has, and the item of its last one. Its form is `carry_forms::carry_ok`'s. Here
//! it is asked what the form alone does not give: that the port counts its members rightly
//! (`counted_rows::word_said`), that the two terms are the sums over the port's own tables
//! (`counted_rows::goes_on_from`), and that no launch of the unit writes a word that they load.
//!
//! It stands beside the form, since a unit may be asked again with more facts (`more_facts`): the
//! form is of the contract alone, and what the first launch says is of the contract that is asked.
use crate::before_record::*;
use crate::counted_rows::*;
use crate::port_points::*;
use crate::unit_port::*;
use crate::unit_sound::*;
use crate::words::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// `own_terms_ok` of one operand.
#[verifier::opaque]
pub open spec fn own_term_ok(f: FrameData, k: ContractData, o: OperandData) -> bool {
    o matches OperandData::Extended { init, body: _, count, own } ==> {
        &&& init < k.inputs@.len()
        &&& word_said(k.den(), init as int)
        &&& goes_on_from(k.den(), init as int, count.den(), own.den())
        &&& offset_kept(f, k.events@, count, count_box(k, init as int))
        &&& offset_kept(f, k.events@, own.last, count_box(k, init as int))
    }
}

/// **The terms of each operand that goes on with the step's own rows are right** (module doc).
#[verifier::opaque]
pub open spec fn own_terms_ok(f: FrameData, k: ContractData) -> bool {
    forall|bi: int, a: int|
        #![trigger k.body@[bi].args@[a]]
        0 <= bi < k.body@.len() && 0 <= a < k.body@[bi].args@.len() ==> own_term_ok(
            f,
            k,
            k.body@[bi].args@[a],
        )
}

/// **Both terms have a value at item `i`**, by the facts on the port's tables.
pub(crate) proof fn lemma_own_terms_defined(h: Here, x: UnitIn, len: u64, bi: int, a: int, i: int)
    requires
        x.at(h) && own_terms_ok(x.a.f, x.k),
        port_shown(x.a.f, x.k, x.b, h.k.body[bi].args[a]->Extended_init as int, len),
        h.k.body[bi].args[a] is Extended,
        0 <= bi < h.k.body.len() && 0 <= a < h.k.body[bi].args.len() && 0 <= i < h.n(),
        crate::carry_forms::carries_ok(h.k),
        forall|p: int|
            0 <= p < h.k.inputs.len() ==> #[trigger] members_defined(h.m, h.args, h.k.inputs[p], i),
    ensures
        operand_defined(h.m, h.args, h.k, h.k.body[bi].args[a], i),
{
    let o = x.k.body@[bi].args@[a];
    let p = h.k.body[bi].args[a]->Extended_init as int;
    lemma_unit_in(h, x);
    lemma_shown_parts(h, x, p, len);
    lemma_shown_counts(x, p, len);
    assert(bi < x.k.body@.len() && a < x.k.body@[bi].args@.len() && h.k.body[bi].args[a] == o.den()
        && h.k.events.len() > 0 && h.k.events[0] == x.k.events@[0].den()) by {
        reveal(ContractData::den);
        assert(h.k.body[bi] == x.k.body@[bi].den());
    }
    assert(h.k.events[0].int_pre =~= asserts_den(entry_facts(x.k.events@))) by {
        reveal(EventData::den);
    }
    assert(own_term_ok(x.a.f, x.k, o)) by {
        reveal(own_terms_ok);
    }
    reveal(own_term_ok);
    assert(crate::carry_forms::carry_ok(h.k, h.k.body[bi].args[a])) by {
        reveal(crate::carry_forms::carries_ok);
    }
    reveal(crate::carry_forms::carry_ok);
    lemma_no_pin();
    if let Some(c) = x.k.inputs@[p].pin {
        lemma_pinned(c.den());
    }
    if let OperandData::Extended { init, body: _, count, own } = o {
        assert(members_defined(h.m, h.args, h.k.inputs[p], i));
        assert(affine_pinned(h.k.inputs[p].members, 1)) by {
            reveal(pin_eval);
        }
        lemma_goes_on_known(h.k, p, h.m, h.args, (count.den(), own.den()), i);
    }
}

/// **No launch of the unit writes a word that the two terms load.** `len` is the length of the
/// values of the port that the operand starts from, and `j` the launch.
pub(crate) proof fn lemma_own_terms_quiet(
    h: Here,
    x: UnitIn,
    at: (int, int, int),
    len: u64,
    j: int,
    m: Mem,
)
    requires
        x.at(h) && own_terms_ok(x.a.f, x.k) && x.runs(j, m),
        0 <= at.0 < h.k.body.len() && 0 <= at.1 < h.k.body[at.0].args.len() && 0 <= at.2 < h.n(),
        h.k.body[at.0].args[at.1] is Extended,
        port_shown(x.a.f, x.k, x.b, h.k.body[at.0].args[at.1]->Extended_init as int, len),
    ensures
        operand_words(h.args, h.k, h.k.body[at.0].args[at.1], at.2).disjoint(x.writes(j, m)),
{
    let (bi, a, i) = at;
    let (o, z) = (x.k.body@[bi].args@[a], x.writes(j, m));
    assert(h.k == x.k.den()) by {
        reveal(UnitIn::at);
    }
    reveal(ContractData::den);
    assert(h.k.body[bi] == x.k.body@[bi].den());
    assert(h.k.body[bi].args[a] == o.den());
    assert(own_term_ok(x.a.f, x.k, o)) by {
        reveal(own_terms_ok);
    }
    reveal(own_term_ok);
    reveal(operand_words);
    if let OperandData::Extended { init, body: _, count, own } = o {
        let p = init as int;
        assert forall|y: Addr|
            operand_words(h.args, h.k, o.den(), i).contains(y) implies !z.contains(y) by {
            reveal(operand_words);
            if pin_reads(h.args, h.k.inputs[p].pin, i, count.den()).contains(y) {
                lemma_count_kept_missed(h, x, (p, len, j), m, count, i, y);
            } else {
                lemma_count_kept_missed(h, x, (p, len, j), m, own.last, i, y);
            }
        }
    }
}

/// `own_term_ok`, soundly, for the operand of a contract whose operands have their form.
fn check_own_term(
    f: &FrameData,
    k: &ContractData,
    o: &OperandData,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, k.events@),
        crate::carry_forms::carry_ok(k.den(), o.den()),
    ensures
        final(seen).right(*f, k.events@),
        ok ==> own_term_ok(*f, *k, *o),
{
    proof {
        reveal(own_term_ok);
        reveal(crate::carry_forms::carry_ok);
        reveal(ContractData::den);
    }
    let (init, count, own) = match o {
        OperandData::Extended { init, body: _, count, own } => (init, count, own),
        _ => return true,
    };
    if *init >= k.inputs.len() as u64 {
        return false;
    }
    let p = *init as usize;
    if !check_word_said(k, p, steps) || !check_goes_on_from(k, p, count, own, steps) {
        return false;
    }
    let bs = count_bounds(k, p);
    check_offset_kept(f, &k.events, count, &bs, seen, steps) && check_offset_kept(
        f,
        &k.events,
        &own.last,
        &bs,
        seen,
        steps,
    )
}

/// `own_terms_ok`, soundly: linear in the operands of the unit.
pub fn check_own_terms(
    f: &FrameData,
    k: &ContractData,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, k.events@),
        crate::carry_forms::carries_ok(k.den()),
    ensures
        final(seen).right(*f, k.events@),
        ok ==> own_terms_ok(*f, *k),
{
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len(),
            seen.right(*f, k.events@),
            crate::carry_forms::carries_ok(k.den()),
            forall|y: int, a: int|
                #![trigger k.body@[y].args@[a]]
                0 <= y < bi && 0 <= a < k.body@[y].args@.len() ==> own_term_ok(
                    *f,
                    *k,
                    k.body@[y].args@[a],
                ),
        decreases k.body@.len() - bi,
    {
        let args = &k.body[bi].args;
        let mut a: usize = 0;
        while a < args.len()
            invariant
                a <= args@.len() && bi < k.body@.len() && args == &k.body@[bi as int].args,
                seen.right(*f, k.events@),
                crate::carry_forms::carries_ok(k.den()),
                forall|y: int| 0 <= y < a ==> own_term_ok(*f, *k, #[trigger] args@[y]),
            decreases args@.len() - a,
        {
            *steps = steps.saturating_add(1);
            proof {
                reveal(crate::carry_forms::carries_ok);
                reveal(ContractData::den);
                assert(k.den().body[bi as int] == k.body@[bi as int].den());
                assert(k.den().body[bi as int].args[a as int] == args@[a as int].den());
            }
            if !check_own_term(f, k, &args[a], seen, steps) {
                return false;
            }
            a += 1;
        }
        bi += 1;
    }
    proof {
        reveal(own_terms_ok);
    }
    true
}

} // verus!
