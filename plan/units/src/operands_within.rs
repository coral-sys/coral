//! **Each operand that takes values of other items names items of its call, and none behind the
//! reader, by the facts of the contract itself** (`check_operands_within`, the core's
//! `operands_within`).
//!
//! What is believed of a kernel that keeps its items apart speaks of every memory in which the
//! contract's facts hold, and not only of those that a run has. So the items that an operand names
//! are bounded by these facts alone: no name of a step and no fact of the plan's entry is used
//! here.
//!
//! The items are a step's tokens, and the table `T` says where each request's begin. The facts are
//! that `T` begins at 0, rises, ends at the live tokens (`request_tokens::TokenOwners`) and is
//! never below 0 (`starts_not_negative`). So each live token `t` has one request `r`, and
//! `0 <= T[r] <= t`:
//! - a carry operand goes on where `t - T[r] - 1 >= 0`, so from token 1 on;
//! - an extended operand up to the reader names the tokens from `T[r]` on.
//!
//! The count of an extended operand has two words more, the request's length and, behind a window,
//! the first position that the token reads. Facts give each of them a value (`count_said`). Where
//! the host counts the port's rows by a word, the facts on that word do (`counted`).
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
use crate::before_record::*;
use crate::counted_rows::{check_goes_on_from, check_word_said};
#[cfg(verus_keep_ghost)]
use crate::counted_rows::word_said;
#[cfg(verus_keep_ghost)]
use crate::carry_forms::goes_on;
use crate::paged_read::*;
use crate::read_check::*;
use crate::request_tokens::*;
use crate::unit::refuse;
use coral_plan_analysis::carries::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::plan_unit;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::{lemma_one_apart, lemma_up_to_reader};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

mod counted;
#[cfg(verus_keep_ghost)]
use counted::{counted, lemma_counted_within, lemma_sum_four, lemma_sum_three};

verus! {

/// See [`check_operands_within`].
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const ITEMS_UNBOUNDED: &'static str =
    "no fact of the contract bounds the items that an operand takes values of";

// ---------------------------------------------------------------- Statements
/// `T[x] >= 0` for every `x < n`.
// verus-lint: allow(no-new-open-spec): a constant fact, compared whole
pub open spec fn starts_not_negative(b: TableAt, n: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![lin_c(n)],
        guards: Seq::empty(),
        conclusion: Affine { linear: lin_c(0), words: seq![(1int, table(b, 0, 0))] },
    }
}

/// The words of `len[x] - T[x + 1] + T[x]`, where `x` is coordinate `d`.
// verus-lint: allow(no-new-open-spec): three words, compared whole
pub open spec fn old_words(f: TokenOwners, lens: TableAt, d: nat) -> Seq<(int, Word)> {
    seq![(1int, table(lens, 0, d)), (-1int, table(f.r.b, 1, d)), (1int, table(f.r.b, 0, d))]
}

/// `len[x] - T[x + 1] + T[x] >= 0` for every live request.
// verus-lint: allow(no-new-open-spec): a constant fact, compared whole
pub open spec fn old_not_negative(f: TokenOwners, lens: TableAt) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![scaled_param(1, f.r.s)],
        guards: Seq::empty(),
        conclusion: Affine { linear: lin_c(0), words: old_words(f, lens, 0) },
    }
}

/// `low[x] >= 0` for every live token.
// verus-lint: allow(no-new-open-spec): a constant fact, compared whole
pub open spec fn low_not_negative(f: TokenOwners, low: TableAt) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![scaled_param(1, f.token_count_param)],
        guards: Seq::empty(),
        conclusion: Affine { linear: lin_c(0), words: seq![(1int, table(low, 0, 0))] },
    }
}

/// **The contract says of its tokens what its operands need**, for the parameters in `ps`.
#[verifier::opaque]
pub open spec fn rows_said(k: ContractData, ps: Seq<Ivl>, f: TokenOwners) -> bool {
    let pre = k.events@[0].int_pre@;
    &&& k.events@.len() > 0
    &&& k.items.den() == (Affine {
        linear: scaled_param(1, f.token_count_param),
        words: Seq::empty(),
    })
    &&& f.facts(pre, ps) && has_fact(pre, starts_not_negative(f.r.b, f.r.n))
}

/// The words of the count `members` of a port with the rows from before the step: the length, the
/// two starts and, behind a window, the first position that the token reads.
// verus-lint: allow(no-new-open-spec): the check compares the words with it
pub open spec fn old_count(f: TokenOwners, lens: TableAt, low: Option<TableAt>) -> Affine {
    let words = match low {
        Some(l) => old_words(f, lens, 3).push((-1int, table(l, 0, 0))),
        None => old_words(f, lens, 3),
    };
    Affine { linear: lin_c(0), words }
}

/// Port `p`'s count is [`old_count`] for some tables, and each word of it has a value by a fact.
#[verifier::opaque]
pub open spec fn count_said(k: ContractData, f: TokenOwners, p: Port) -> bool {
    let pre = k.events@[0].int_pre@;
    exists|lens: TableAt, low: Option<TableAt>|
        p.members == #[trigger] old_count(f, lens, low) && has_fact(pre, old_not_negative(f, lens))
            && (low matches Some(l) ==> has_fact(pre, low_not_negative(f, l)))
}

/// Operand `o` goes by the tokens of `f`.
#[verifier::opaque]
pub closed spec fn by_rows(k: ContractData, f: TokenOwners, o: Operand) -> bool {
    let c = k.den();
    match o {
        Operand::Input(_) | Operand::Body(_) => true,
        Operand::Carry { init, cont, .. } => init < c.inputs.len()
            && c.inputs[init as int].pin.get() == Some(f.pin()) && cont == goes_on(f.pin()),
        Operand::Extended { init, count, own, .. } => {
            let p = c.inputs[init as int];
            &&& init < c.inputs.len() && p.pin.get() == Some(f.pin())
            &&& before_record_port(p) && count_said(k, f, p) && count == up_to_token(p.members)
                && own == up_to_reader() || counted(c, f, init as int, count, own)
        },
    }
}

// ---------------------------------------------------------------- Proofs
/// A fact of the first event holds in each memory that a call may start from.
proof fn lemma_said(k: ContractData, m: Mem, args: Args, a: MemAssert)
    requires
        k.events@.len() > 0 && has_fact(k.events@[0].int_pre@, a),
        entry_int_pre_holds(k.den(), args, m),
    ensures
        fact_holds(m, args, a),
{
    reveal(has_fact);
    reveal(ContractData::den);
    reveal(EventData::den);
    let pre = k.events@[0].int_pre@;
    let x = choose|x: int| 0 <= x < pre.len() && #[trigger] pre[x].den() == a;
    let c = k.den();
    assert(c.events[0] == k.events@[0].den());
    assert(c.events[0].int_pre[x] == a);
    assert(entry_fact(c, args, 0, a)) by {
        reveal(entry_fact);
    }
    reveal(entry_int_pre_holds);
}

/// The tokens' facts hold there.
proof fn lemma_rows_held(k: ContractData, ps: Seq<Ivl>, f: TokenOwners, m: Mem, args: Args)
    requires
        rows_said(k, ps, f) && params_in(args, ps),
        entry_int_pre_holds(k.den(), args, m),
    ensures
        f.held(m, args),
        fact_holds(m, args, starts_not_negative(f.r.b, f.r.n)),
        item_count(m, args, k.den()) == f.live(args),
{
    reveal(rows_said);
    reveal(TokenOwners::facts);
    reveal(TokenOwners::held);
    lemma_said(k, m, args, f.r.grows());
    lemma_said(k, m, args, f.starts_low());
    lemma_said(k, m, args, f.starts_end());
    lemma_said(k, m, args, starts_not_negative(f.r.b, f.r.n));
    lemma_params_ints(args, ps);
    reveal(params_in);
    assert(within(args.ints[ParamId(f.r.s as nat)], ps[f.r.s as int]));
    lemma_param_at(args, Seq::empty(), 1, f.token_count_param as nat);
    lemma_no_words(m, args, Seq::empty(), scaled_param(1, f.token_count_param));
    reveal(ContractData::den);
}

/// **Each live token has its request, which begins at token 0 or later and not behind it.**
proof fn lemma_request_there(f: TokenOwners, m: Mem, args: Args, i: int) -> (s: int)
    requires
        f.held(m, args),
        fact_holds(m, args, starts_not_negative(f.r.b, f.r.n)),
        0 <= i < f.live(args),
    ensures
        0 <= s < f.requests(args),
        pinned_at(m, args, f.pin(), i) == Some(s),
        entry(m, args, f.r.b, s) matches Some(a) && 0 <= a <= i,
        entry(m, args, f.r.b, s + 1) is Some,
        f.request_of(m, args, i, s),
{
    let s = lemma_token_request(m, args, f, i);
    lemma_pin_request(m, args, f, i, s);
    let c = starts_not_negative(f.r.b, f.r.n)->AllHold_conclusion;
    assert(0 <= f.requests(args) <= f.r.n) by {
        reveal(TokenOwners::held);
    }
    lemma_const_at(args, seq![s], f.r.n);
    lemma_fact_one(m, args, lin_c(f.r.n), c, s);
    lemma_one_word_at(m, args, seq![s], lin_c(0), 1, table(f.r.b, 0, 0));
    lemma_table_at(m, args, seq![s], f.r.b, 0, 0);
    lemma_const_at(args, seq![s], 0);
    s
}

/// A carry operand that goes on has an item before it.
proof fn lemma_carry_within(k: ContractData, f: TokenOwners, m: Mem, args: Args, o: Operand, i: int)
    requires
        f.held(m, args) && fact_holds(m, args, starts_not_negative(f.r.b, f.r.n)),
        0 <= i < f.live(args) && by_rows(k, f, o) && o is Carry,
    ensures
        operand_within(k.den(), args, m, o, i),
{
    reveal(by_rows);
    let s = lemma_request_there(f, m, args, i);
    if let Operand::Carry { init, body: _, cont } = o {
        let (c, pt) = (k.den(), pin_point(i, 0, s));
        assert(cont == (Affine {
            linear: dims_lin(-1, seq![(1, 0)]),
            words: seq![(-1int, table(f.r.b, 0, 3))],
        })) by {
            reveal(goes_on);
        }
        lemma_token_guard(m, args, pt, -1, 1, -1, table(f.r.b, 0, 3));
        lemma_table_at(m, args, pt, f.r.b, 0, 3);
        assert(affine_pinned(cont, 1)) by {
            reveal(affine_pinned);
            reveal(linear_pinned);
        }
        assert(carry_eval(m, args, c, init, cont, i) == eval_affine(m, args, pt, cont)) by {
            reveal(carry_eval);
            reveal(pin_eval);
        }
        reveal(operand_within);
    }
}

/// The length of the token's request has a value: the fact on what a request had says so.
proof fn lemma_length_there(
    k: ContractData,
    f: TokenOwners,
    m: Mem,
    args: Args,
    lens: TableAt,
    i: int,
    s: int,
)
    requires
        k.events@.len() > 0 && entry_int_pre_holds(k.den(), args, m),
        f.held(m, args) && 0 <= s < f.requests(args),
        has_fact(k.events@[0].int_pre@, old_not_negative(f, lens)),
    ensures
        word_value(m, args, pin_point(i, 0, s), table(lens, 0, 3)) is Some,
{
    hide(word_value);
    let (pt, q) = (pin_point(i, 0, s), seq![s]);
    lemma_said(k, m, args, old_not_negative(f, lens));
    assert(args.ints.contains_key(ParamId(f.r.s as nat))) by {
        reveal(TokenOwners::held);
    }
    lemma_param_at(args, q, 1, f.r.s as nat);
    let old = old_not_negative(f, lens)->AllHold_conclusion;
    lemma_fact_one(m, args, scaled_param(1, f.r.s), old, s);
    lemma_sum_three(
        m,
        args,
        q,
        lin_c(0),
        (1int, table(lens, 0, 0)),
        (-1int, table(f.r.b, 1, 0)),
        (1int, table(f.r.b, 0, 0)),
    );
    lemma_table_at(m, args, q, lens, 0, 0);
    lemma_table_at(m, args, pt, lens, 0, 3);
}

/// So has the first position that the token reads behind a window.
proof fn lemma_low_there(
    k: ContractData,
    f: TokenOwners,
    m: Mem,
    args: Args,
    low: TableAt,
    i: int,
    s: int,
)
    requires
        k.events@.len() > 0 && entry_int_pre_holds(k.den(), args, m),
        f.held(m, args) && 0 <= i < f.live(args),
        has_fact(k.events@[0].int_pre@, low_not_negative(f, low)),
    ensures
        word_value(m, args, pin_point(i, 0, s), table(low, 0, 0)) is Some,
{
    lemma_said(k, m, args, low_not_negative(f, low));
    reveal(TokenOwners::held);
    lemma_param_at(args, seq![i], 1, f.token_count_param as nat);
    let c = low_not_negative(f, low)->AllHold_conclusion;
    lemma_fact_one(m, args, scaled_param(1, f.token_count_param), c, i);
    lemma_one_word_at(m, args, seq![i], lin_c(0), 1, table(low, 0, 0));
    lemma_table_at(m, args, seq![i], low, 0, 0);
    lemma_table_at(m, args, pin_point(i, 0, s), low, 0, 0);
}

/// The port's count has a value: each of its words has one.
proof fn lemma_old_there(
    k: ContractData,
    f: TokenOwners,
    m: Mem,
    args: Args,
    p: Port,
    i: int,
    s: int,
)
    requires
        k.events@.len() > 0 && entry_int_pre_holds(k.den(), args, m),
        f.held(m, args) && 0 <= i < f.live(args) && 0 <= s < f.requests(args),
        count_said(k, f, p),
        entry(m, args, f.r.b, s) is Some && entry(m, args, f.r.b, s + 1) is Some,
    ensures
        affine_pinned(p.members, 1) && p.members.words.len() >= 3,
        eval_affine(m, args, pin_point(i, 0, s), p.members) is Some,
{
    hide(word_value);
    reveal(count_said);
    let (lens, low) = choose|lens: TableAt, low: Option<TableAt>|
        p.members == #[trigger] old_count(f, lens, low) && has_fact(
            k.events@[0].int_pre@,
            old_not_negative(f, lens),
        ) && (low matches Some(l) ==> has_fact(k.events@[0].int_pre@, low_not_negative(f, l)));
    let pt = pin_point(i, 0, s);
    let (x, y1, y0) = (
        (1int, table(lens, 0, 3)),
        (-1int, table(f.r.b, 1, 3)),
        (1int, table(f.r.b, 0, 3)),
    );
    lemma_length_there(k, f, m, args, lens, i, s);
    lemma_table_at(m, args, pt, f.r.b, 1, 3);
    lemma_table_at(m, args, pt, f.r.b, 0, 3);
    lemma_const_at(args, pt, 0);
    match low {
        None => {
            assert(p.members.words =~= seq![x, y1, y0]);
            lemma_sum_three(m, args, pt, lin_c(0), x, y1, y0);
        },
        Some(l) => {
            let w = (-1int, table(l, 0, 0));
            lemma_low_there(k, f, m, args, l, i, s);
            assert(p.members.words =~= seq![x, y1, y0, w]);
            lemma_sum_four(m, args, pt, lin_c(0), (x, y1), (y0, w));
        },
    }
    assert(affine_pinned(p.members, 1)) by {
        reveal(affine_pinned);
        reveal(linear_pinned);
    }
}

/// How many rows the port has from before the step, and that the count is that and the tokens from
/// the request's first one up to the reader.
proof fn lemma_counts(k: ContractData, f: TokenOwners, m: Mem, args: Args, p: Port, i: int, s: int)
    requires
        k.events@.len() > 0 && entry_int_pre_holds(k.den(), args, m),
        f.held(m, args) && 0 <= i < f.live(args) && 0 <= s < f.requests(args),
        before_record_port(p) && count_said(k, f, p) && p.pin.get() == Some(f.pin()),
        entry(m, args, f.r.b, s) is Some && entry(m, args, f.r.b, s + 1) is Some,
    ensures
        affine_pinned(p.members, 1) && affine_pinned(up_to_token(p.members), 1),
        eval_affine(m, args, pin_point(i, 0, s), p.members) matches Some(had) && eval_affine(
            m,
            args,
            pin_point(i, 0, s),
            up_to_token(p.members),
        ) == Some(had + i - entry(m, args, f.r.b, s)->Some_0 + 1),
{
    hide(eval_affine);
    let pt = pin_point(i, 0, s);
    lemma_old_there(k, f, m, args, p, i, s);
    // A count of so many words is the sum itself, not a word of the host.
    assert(p.members == port_cut(p.view));
    lemma_up_to_token_value(m, args, p, i, s);
    lemma_table_at(m, args, pt, f.r.b, 0, 3);
    lemma_token_guard(m, args, pt, 0, 1, -1, table(f.r.b, 0, 3));
    lemma_up_to_token_pinned(p.members);
}

/// An extended operand up to the reader names the tokens of the reader's request.
proof fn lemma_extended_within(
    k: ContractData,
    f: TokenOwners,
    m: Mem,
    args: Args,
    o: Operand,
    i: int,
)
    requires
        k.events@.len() > 0 && entry_int_pre_holds(k.den(), args, m),
        f.held(m, args) && fact_holds(m, args, starts_not_negative(f.r.b, f.r.n)),
        0 <= i < f.live(args) && by_rows(k, f, o) && o is Extended,
    ensures
        operand_within(k.den(), args, m, o, i),
{
    reveal(by_rows);
    let s = lemma_request_there(f, m, args, i);
    if let Operand::Extended { init, body: _, count, own } = o {
        let c = k.den();
        let p = c.inputs[init as int];
        if counted(c, f, init as int, count, own) {
            lemma_counted_within(c, f, m, args, o, i, s);
            return;
        }
        lemma_counts(k, f, m, args, p, i, s);
        lemma_up_to_reader(c, args, m, init, i);
        let pt = pin_point(i, 0, s);
        assert(carry_eval(m, args, c, init, count, i) == eval_affine(m, args, pt, count)
            && member_count(m, args, p, i) == eval_affine(m, args, pt, p.members)->Some_0) by {
            reveal(carry_eval);
            reveal(pin_eval);
        }
        let (had, n) = (
            member_count(m, args, p, i),
            carry_eval(m, args, c, init, count, i)->Some_0,
        );
        let last = carry_eval(m, args, c, init, own.last, i)->Some_0;
        lemma_one_apart(last, own.every, n, had);
        reveal(operand_within);
    }
}

/// Every operand of a contract whose tokens go by `f` is within the call.
proof fn lemma_operands_within(
    k: ContractData,
    ps: Seq<Ivl>,
    f: TokenOwners,
    m: Mem,
    args: Args,
    o: Operand,
    i: int,
)
    requires
        rows_said(k, ps, f) && params_in(args, ps) && by_rows(k, f, o),
        entry_int_pre_holds(k.den(), args, m) && 0 <= i < item_count(m, args, k.den()),
    ensures
        operand_within(k.den(), args, m, o, i),
{
    lemma_rows_held(k, ps, f, m, args);
    assert(k.events@.len() > 0) by {
        reveal(rows_said);
    }
    match o {
        Operand::Input(_) | Operand::Body(_) => {
            reveal(operand_within);
        },
        Operand::Carry { .. } => lemma_carry_within(k, f, m, args, o, i),
        Operand::Extended { .. } => lemma_extended_within(k, f, m, args, o, i),
    }
}

/// Operand `o` takes no value of another item, or it goes by some tokens of which the contract says
/// what is needed. Each operand has its own: a unit that runs for several ranks has a table of
/// first tokens for each.
#[verifier::opaque]
pub open spec fn operand_said(k: ContractData, ps: Seq<Ivl>, o: Operand) -> bool {
    ||| o is Input || o is Body
    ||| exists|f: TokenOwners| rows_said(k, ps, f) && #[trigger] by_rows(k, f, o)
}

/// What the check has found of one contract: it has no event, so no call; or its operands take no
/// value of another item; or each goes by tokens of it.
#[verifier::opaque]
pub open spec fn contract_within(k: ContractData, ps: Seq<Ivl>) -> bool {
    ||| k.events@.len() == 0
    ||| no_other_items(k.den())
    ||| forall|b: int, a: int|
        #![trigger k.den().body[b].args[a]]
        0 <= b < k.den().body.len() && 0 <= a < k.den().body[b].args.len() ==> operand_said(
            k,
            ps,
            k.den().body[b].args[a],
        )
}

/// **The contracts give the core's clause.**
proof fn lemma_deployment_within(d: DeploymentData)
    requires
        forall|q: int, u: int|
            #![trigger d.plans@[q].units@[u]]
            0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> {
                let c = d.plans@[q].units@[u].contract.0;
                c < d.contracts@.len() && contract_within(
                    d.contracts@[c as int],
                    d.plans@[q].frame.params@,
                )
            },
    ensures
        operands_within(d.den()),
{
    let dd = d.den();
    assert forall|at: (nat, ContractId), args: Args, m: Mem, i: int, b: int, a: int|
        #![trigger run_can_call(dd, at, args, m, i), dd.contracts[at.1].body[b].args[a]]
        at.0 < dd.plans.len() && run_can_call(dd, at, args, m, i) && 0 <= b
            < dd.contracts[at.1].body.len() && 0 <= a
            < dd.contracts[at.1].body[b].args.len() implies operand_within(
        dd.contracts[at.1],
        args,
        m,
        dd.contracts[at.1].body[b].args[a],
        i,
    ) by {
        reveal(contract_within);
        reveal(run_can_call);
        reveal(plan_runs);
        let q = at.0 as int;
        let u = choose|u: int|
            0 <= u < dd.plans[q].units.len() && (#[trigger] plan_unit(dd, at.0, u)).contract
                == at.1;
        reveal(PlanData::den);
        let c = d.plans@[q].units@[u].contract.0;
        assert(dd.plans[q] == d.plans@[q].den());
        assert(dd.plans[q].units[u] == d.plans@[q].units@[u].den());
        let k = d.contracts@[c as int];
        let ps = d.plans@[q].frame.params@;
        assert(dd.contracts[at.1] == k.den());
        let o = k.den().body[b].args[a];
        lemma_frame_params(dd, at.0, args, d.plans@[q].frame);
        assert(k.den().events.len() == k.events@.len()) by {
            reveal(ContractData::den);
        }
        if no_other_items(k.den()) {
            reveal(no_other_items);
            reveal(operand_within);
        } else {
            assert(operand_said(k, ps, o));
            reveal(operand_said);
            if o is Input || o is Body {
                reveal(operand_within);
            } else {
                let f = choose|f: TokenOwners| rows_said(k, ps, f) && #[trigger] by_rows(k, f, o);
                lemma_operands_within(k, ps, f, m, args, o, i);
            }
        }
    }
    reveal(operands_within);
}

// ---------------------------------------------------------------- Executable
/// The tokens of a contract, as the check reads them off a pin.
#[derive(Clone, Copy)]
struct RowsAt {
    /// The table of the first tokens.
    b: TableAt,
    /// The parameter of the live request count.
    s: u64,
    /// The parameter of the live token count.
    t: u64,
    /// The requests that the facts cover.
    n: i64,
}

impl RowsAt {
    spec fn owners(self) -> TokenOwners {
        TokenOwners {
            r: TokenStarts { b: self.b, s: self.s, pp: 0, n: self.n as int },
            token_count_param: self.t,
        }
    }
}

/// The port that an operand starts from, if it takes values of other items.
fn start_of(o: &OperandData) -> (r: Option<u64>)
    ensures
        match o.den() {
            Operand::Input(_) | Operand::Body(_) => r is None,
            Operand::Carry { init, .. } | Operand::Extended { init, .. } => r == Some(init as u64)
                && init <= u64::MAX,
        },
{
    match o {
        OperandData::Input(_) | OperandData::Body(_) => None,
        OperandData::Carry { init, .. } | OperandData::Extended { init, .. } => Some(*init),
    }
}

/// The table that word `w` is an entry of, where its index has a number and one coordinate.
fn table_of(w: &WordData) -> (r: TableAt) {
    TableAt { buf: w.buffer.0, at: w.index.constant }
}

/// The tokens of `k`, by the pin of port `p`, if the contract says of them what is needed.
fn find_rows(k: &ContractData, ps: &[Ivl], p: u64, steps: &mut u64) -> (r: Option<RowsAt>)
    requires
        k.events@.len() > 0,
    ensures
        r matches Some(x) ==> rows_said(*k, ps@, x.owners()),
{
    if p >= k.inputs.len() as u64 || !k.items.words.is_empty() {
        return None;
    }
    let t = param_of(&k.items.linear)?;
    let Some(pin) = &k.inputs[p as usize].pin else { return None };
    if pin.guards.is_empty() || pin.guards[0].words.is_empty() {
        return None;
    }
    let b = table_of(&pin.guards[0].words[0].1);
    let s = param_of(&pin.count)?;
    if s >= ps.len() as u64 || t >= ps.len() as u64 || ps[s as usize].0 < 0 {
        return None;
    }
    let pre = &k.events[0].int_pre;
    let n = find_starts_rise_fact(pre, b, ps[s as usize].1, steps)?;
    let begins = one_word_data(const_data(0), -1, entry_data(b.buf, const_data(b.at)));
    let ends = one_word_data(param_data(-1, t), 1, entry_data(b.buf, param_from_data(b.at, s)));
    let there = one_word_data(const_data(0), 1, table_data(b, 0, 0));
    if !plain_fact_in(pre, None, begins, steps) || !plain_fact_in(pre, None, ends, steps)
        || !plain_fact_in(pre, Some(const_data(n)), there, steps) {
        return None;
    }
    let x = RowsAt { b, s, t, n };
    proof {
        let f = x.owners();
        assert(begins.den() == f.starts_low()->AllHold_conclusion);
        assert(ends.den() == f.starts_end()->AllHold_conclusion);
        assert(there.den() == starts_not_negative(b, n as int)->AllHold_conclusion);
        reveal(TokenOwners::facts);
        assert(f.r.grows() == (TokenStarts { b, s, pp: 0, n: n as int }).grows());
        assert(k.items.den().words =~= Seq::empty());
        reveal(rows_said);
    }
    Some(x)
}

/// The pin is that of the tokens `x`.
fn pin_is_of(pin: &PinData, x: &RowsAt) -> (r: bool)
    ensures
        r ==> pin.den() == x.owners().pin(),
{
    if pin.guards.len() != 2 || !token_guard_is(&pin.guards[0], 1, 0, x.b, 0) || !token_guard_is(
        &pin.guards[1],
        -1,
        -1,
        x.b,
        1,
    ) {
        return false;
    }
    let Some(s) = param_of(&pin.count) else { return false };
    assert(pin.den().guards =~= x.owners().pin().guards);
    s == x.s
}

/// `count_said` of port `p`, soundly.
fn check_count_said(k: &ContractData, x: &RowsAt, p: &PortData, steps: &mut u64) -> (r: bool)
    requires
        k.events@.len() > 0,
    ensures
        r ==> count_said(*k, x.owners(), p.den()),
{
    let ws = &p.members.words;
    if ws.len() != 3 && ws.len() != 4 || !check_is_constant_linear(&p.members.linear, 0) {
        return false;
    }
    let lens = table_of(&ws[0].1);
    if ws[0].0 != 1 || ws[1].0 != -1 || ws[2].0 != 1 || !table_is(&ws[0].1, lens, 0, 3)
        || !table_is(&ws[1].1, x.b, 1, 3) || !table_is(&ws[2].1, x.b, 0, 3) {
        return false;
    }
    let pre = &k.events[0].int_pre;
    let words =
        vec![
        (1, table_data(lens, 0, 0)),
        (-1, table_data(x.b, 1, 0)),
        (1, table_data(x.b, 0, 0)),
    ];
    let old = AffineData { linear: const_data(0), words };
    let ghost f = x.owners();
    assert(old.den().words =~= old_not_negative(f, lens)->AllHold_conclusion.words);
    if !plain_fact_in(pre, Some(param_data(1, x.s)), old, steps) {
        return false;
    }
    if ws.len() == 3 {
        proof {
            assert(p.members.den().words =~= old_count(f, lens, None).words);
            reveal(count_said);
            assert(p.den().members == old_count(f, lens, None));
        }
        return true;
    }
    let low = table_of(&ws[3].1);
    if ws[3].0 != -1 || !table_is(&ws[3].1, low, 0, 0) || !plain_fact_in(
        pre,
        Some(param_data(1, x.t)),
        one_word_data(const_data(0), 1, table_data(low, 0, 0)),
        steps,
    ) {
        return false;
    }
    proof {
        assert(p.members.den().words =~= old_count(f, lens, Some(low)).words);
        reveal(count_said);
        assert(p.den().members == old_count(f, lens, Some(low)));
    }
    true
}

/// `counted`, soundly, of a port whose count is one word.
fn check_counted(
    k: &ContractData,
    x: &RowsAt,
    p: usize,
    count: &AffineData,
    own: &OwnItemsData,
    steps: &mut u64,
) -> (r: bool)
    requires
        p < k.inputs@.len() && k.inputs@[p as int].members.words@.len() == 1,
        k.inputs@[p as int].den().pin.get() == Some(x.owners().pin()),
        before_record_port(k.inputs@[p as int].den()),
        k.items.den().linear == scaled_param(1, x.owners().token_count_param),
    ensures
        r ==> counted(k.den(), x.owners(), p as int, count.den(), own.den()),
{
    proof {
        reveal(ContractData::den);
        assert(k.den().inputs[p as int] == k.inputs@[p as int].den());
    }
    let ok = check_word_said(k, p, steps) && check_goes_on_from(k, p, count, own, steps);
    proof {
        if ok {
            let port = k.den().inputs[p as int];
            assert(port.members.words.len() == 1);
            assert(port.members != port_cut(port.view));
            reveal(word_said);
            reveal(counted);
        }
    }
    ok
}

/// `by_rows` of operand `o`, soundly.
fn check_by_rows(k: &ContractData, x: &RowsAt, o: &OperandData, steps: &mut u64) -> (r: bool)
    requires
        k.events@.len() > 0,
        k.items.den().linear == scaled_param(1, x.owners().token_count_param),
    ensures
        r ==> by_rows(*k, x.owners(), o.den()),
{
    proof {
        reveal(by_rows);
        reveal(ContractData::den);
    }
    let Some(init) = start_of(o) else { return true };
    if init >= k.inputs.len() as u64 {
        return false;
    }
    let p = &k.inputs[init as usize];
    let Some(pin) = &p.pin else { return false };
    if !pin_is_of(pin, x) {
        return false;
    }
    proof {
        lemma_pinned(pin.den());
        assert(k.den().inputs[init as int] == p.den());
    }
    match o {
        OperandData::Carry { cont, .. } => {
            let ok = token_guard_is(cont, 1, -1, x.b, 0);
            proof {
                reveal(goes_on);
                assert(goes_on(x.owners().pin()).linear =~= dims_lin(-1, seq![(1, 0)]));
            }
            ok
        },
        OperandData::Extended { count, own, .. } => {
            if !check_before_record_port(p) {
                return false;
            }
            if p.members.words.len() == 1 {
                return check_counted(k, x, init as usize, count, own, steps);
            }
            check_up_to_token(count, &p.members) && own.check_up_to_reader() && check_count_said(
                k,
                x,
                p,
                steps,
            )
        },
        _ => true,
    }
}

/// The tokens by which the pin of port `p` goes: those of `rows` that have its table, or else those
/// that the contract's facts give, which are kept there. A contract has few tables and many
/// operands.
fn find_kept_rows(
    k: &ContractData,
    ps: &[Ivl],
    p: u64,
    rows: &mut Vec<RowsAt>,
    steps: &mut u64,
) -> (r: Option<RowsAt>)
    requires
        k.events@.len() > 0,
        forall|j: int|
            0 <= j < old(rows)@.len() ==> rows_said(*k, ps@, (#[trigger] old(rows)@[j]).owners()),
    ensures
        forall|j: int|
            0 <= j < final(rows)@.len() ==> rows_said(
                *k,
                ps@,
                (#[trigger] final(rows)@[j]).owners(),
            ),
        r matches Some(x) ==> rows_said(*k, ps@, x.owners()),
{
    if p >= k.inputs.len() as u64 {
        return None;
    }
    let pin = k.inputs[p as usize].pin.as_ref()?;
    let mut j: usize = 0;
    while j < rows.len()
        invariant
            j <= rows@.len(),
            forall|y: int|
                0 <= y < rows@.len() ==> rows_said(*k, ps@, (#[trigger] rows@[y]).owners()),
        decreases rows@.len() - j,
    {
        *steps = steps.saturating_add(1);
        if pin_is_of(pin, &rows[j]) {
            return Some(rows[j]);
        }
        j += 1;
    }
    let x = find_rows(k, ps, p, steps)?;
    rows.push(x);
    Some(x)
}

/// `operand_said`, soundly; else the port that the operand starts from.
fn check_operand_said(
    k: &ContractData,
    ps: &[Ivl],
    o: &OperandData,
    rows: &mut Vec<RowsAt>,
    steps: &mut u64,
) -> (r: Result<(), u64>)
    requires
        k.events@.len() > 0,
        forall|j: int|
            0 <= j < old(rows)@.len() ==> rows_said(*k, ps@, (#[trigger] old(rows)@[j]).owners()),
    ensures
        forall|j: int|
            0 <= j < final(rows)@.len() ==> rows_said(
                *k,
                ps@,
                (#[trigger] final(rows)@[j]).owners(),
            ),
        r is Ok ==> operand_said(*k, ps@, o.den()),
{
    proof {
        reveal(operand_said);
    }
    let Some(p) = start_of(o) else { return Ok(()) };
    let Some(x) = find_kept_rows(k, ps, p, rows, steps) else { return Err(p) };
    assert(k.items.den().linear == scaled_param(1, x.owners().token_count_param)) by {
        reveal(rows_said);
    }
    if check_by_rows(k, &x, o, steps) {
        Ok(())
    } else {
        Err(p)
    }
}

/// `contract_within`, soundly; else the port of the first operand that is not bounded.
fn check_contract_within(k: &ContractData, ps: &[Ivl], steps: &mut u64) -> (r: Result<(), u64>)
    ensures
        r is Ok ==> contract_within(*k, ps@),
{
    proof {
        reveal(contract_within);
    }
    if k.events.is_empty() || check_no_other_items(k) {
        return Ok(());
    }
    let mut rows: Vec<RowsAt> = Vec::new();
    let ghost dk = k.den();
    proof {
        reveal(ContractData::den);
    }
    let mut b: usize = 0;
    while b < k.body.len()
        invariant
            k.events@.len() > 0 && dk == k.den() && b <= k.body@.len() == dk.body.len(),
            forall|y: int| 0 <= y < k.body@.len() ==> #[trigger] dk.body[y] == k.body@[y].den(),
            forall|j: int|
                0 <= j < rows@.len() ==> rows_said(*k, ps@, (#[trigger] rows@[j]).owners()),
            forall|y: int, a: int|
                #![trigger dk.body[y].args[a]]
                0 <= y < b && 0 <= a < dk.body[y].args.len() ==> operand_said(
                    *k,
                    ps@,
                    dk.body[y].args[a],
                ),
        decreases k.body@.len() - b,
    {
        let args = &k.body[b].args;
        let mut a: usize = 0;
        while a < args.len()
            invariant
                k.events@.len() > 0 && dk == k.den() && b < k.body@.len() == dk.body.len(),
                *args == k.body@[b as int].args && a <= args@.len() == dk.body[b as int].args.len(),
                forall|y: int|
                    0 <= y < args@.len() ==> #[trigger] dk.body[b as int].args[y] == args@[y].den(),
                forall|j: int|
                    0 <= j < rows@.len() ==> rows_said(*k, ps@, (#[trigger] rows@[j]).owners()),
                forall|y: int, z: int|
                    #![trigger dk.body[y].args[z]]
                    0 <= y <= b && 0 <= z < dk.body[y].args.len() && (y < b || z < a)
                        ==> operand_said(*k, ps@, dk.body[y].args[z]),
            decreases args@.len() - a,
        {
            *steps = steps.saturating_add(1);
            assert(dk.body[b as int].args[a as int] == args@[a as int].den());
            check_operand_said(k, ps, &args[a], &mut rows, steps)?;
            a += 1;
        }
        b += 1;
    }
    Ok(())
}

/// **Every unit's contract bounds the items that its operands name**, for each plan that runs it.
///
/// # Errors
/// The first unit whose contract does not, by the port that its operand starts from
/// ([`ITEMS_UNBOUNDED`]).
pub fn check_operands_within(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> operands_within(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|x: int, u: int|
                #![trigger d.plans@[x].units@[u]]
                0 <= x < q && 0 <= u < d.plans@[x].units@.len() ==> {
                    let c = d.plans@[x].units@[u].contract.0;
                    c < d.contracts@.len() && contract_within(
                        d.contracts@[c as int],
                        d.plans@[x].frame.params@,
                    )
                },
        decreases d.plans@.len() - q,
    {
        let pl = &d.plans[q];
        let mut u: usize = 0;
        while u < pl.units.len()
            invariant
                q < d.plans@.len() && *pl == d.plans@[q as int] && u <= pl.units@.len(),
                forall|x: int, y: int|
                    #![trigger d.plans@[x].units@[y]]
                    0 <= x <= q && 0 <= y < d.plans@[x].units@.len() && (x < q || y < u) ==> {
                        let c = d.plans@[x].units@[y].contract.0;
                        c < d.contracts@.len() && contract_within(
                            d.contracts@[c as int],
                            d.plans@[x].frame.params@,
                        )
                    },
            decreases pl.units@.len() - u,
        {
            let c = pl.units[u].contract;
            let site = Site {
                plan: Some(q as u64),
                unit: Some(UnitIx(u as u64)),
                contract: Some(c),
                buffer: None,
                port: None,
                node: None,
            };
            if c.0 >= d.contracts.len() as u64 {
                return Err(refuse(ITEMS_UNBOUNDED, site, None, Vec::new()));
            }
            if let Err(p) = check_contract_within(
                &d.contracts[c.0 as usize],
                pl.frame.params.as_slice(),
                steps,
            ) {
                return Err(refuse(ITEMS_UNBOUNDED, site, Some(p), Vec::new()));
            }
            u += 1;
        }
        q += 1;
    }
    proof {
        lemma_deployment_within(*d);
    }
    Ok(())
}

} // verus!
