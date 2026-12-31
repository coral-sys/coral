//! The executable check of a paged read (`read_points::ReadForm`): the port is the served attention
//! read, term by term, and the unit's first event has the facts its coverage rests on. It reads the
//! numbers off the port, builds the terms they give, and compares; a term in another form is
//! refused with the cause.
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use crate::request_tokens::*;
use crate::paged_read::*;
use coral_plan_analysis::ranges::*;
use crate::read_points::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Why a paged read is refused, beside `paged_read`'s causes: each a fixed phrase, asserted by its
/// test.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_ITEMS: &'static str =
    "a paged read's tokens are not the unit's items, one live-count parameter";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_PAGES: &'static str =
    "a paged read's positions are not its pages times the positions a page";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_END_GUARD: &'static str = "a paged read does not stop at the token's own position";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_COUNT: &'static str =
    "a paged read's member count is not the token's own position plus one";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_PIN: &'static str = "a paged read's member count is not read at the token's request";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_FIRST: &'static str = "no fact says that the first query start is 0";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_LAST: &'static str =
    "no fact says that the last live query start is the token count";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_LONGEST: &'static str =
    "no fact says that no request is longer than the block table";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_TOKENS: &'static str =
    "no fact says that every live request is at least as long as its tokens of the step";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_WHOLE: &'static str =
    "no fact says that every block a token reads is closed up to the token's own position";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_NONE_LEFT: &'static str =
    "no fact says that a token reads every block that is closed up to its own position";

/// See `READ_ITEMS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_CLOSED_LOW: &'static str =
    "no fact says that every live token's number of closed blocks is 0 or more";

/// Each position is a block of its own.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const READ_ONE: &'static str =
    "a paged read counts blocks of one position: that is the read of each position";

// ---------------------------------------------------------------- The terms, as data
/// `k` times parameter `p`.
pub(crate) fn param_data(k: i64, p: u64) -> (r: LinearData)
    ensures
        r.den() == scaled_param(k as int, p),
{
    let r = LinearData {
        constant: 0,
        terms: vec![(k, VarData::Param(ParamIx(p)))],
        stride_terms: Vec::new(),
    };
    assert(r.den().terms =~= scaled_param(k as int, p).terms);
    assert(r.den().stride_terms =~= Seq::empty());
    r
}

/// `c` plus parameter `p`.
pub(crate) fn param_from_data(c: i64, p: u64) -> (r: LinearData)
    ensures
        r.den() == param_from(c as int, p),
{
    let r = LinearData {
        constant: c,
        terms: vec![(1, VarData::Param(ParamIx(p)))],
        stride_terms: Vec::new(),
    };
    assert(r.den().terms =~= param_from(c as int, p).terms);
    assert(r.den().stride_terms =~= Seq::empty());
    r
}

/// The constant `c`.
pub(crate) fn const_data(c: i64) -> (r: LinearData)
    ensures
        r.den() == lin_c(c as int),
{
    let r = LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() };
    assert(r.den().terms =~= Seq::empty());
    assert(r.den().stride_terms =~= Seq::empty());
    r
}

/// Entry `coordinate d + more` of table `b`.
pub(crate) fn table_data(b: TableAt, more: i64, d: u64) -> (r: WordData)
    requires
        i64::MIN <= b.at + more <= i64::MAX,
    ensures
        r.den() == table(b, more as int, d as nat),
{
    let index = LinearData {
        constant: b.at + more,
        terms: vec![(1, VarData::Dim(d))],
        stride_terms: Vec::new(),
    };
    assert(index.den().terms =~= dims_lin(b.at + more, seq![(1int, d as nat)]).terms);
    assert(index.den().stride_terms =~= Seq::empty());
    WordData { buffer: BufferIx(b.buf), index, kind: WordKindData::I32 }
}

/// Word `index` of buffer `b`.
pub(crate) fn entry_data(b: u64, index: LinearData) -> (r: WordData)
    ensures
        r.den() == (Word { buffer: BufferId(b as nat), index: index.den(), kind: WordKind::I32 }),
{
    WordData { buffer: BufferIx(b), index, kind: WordKindData::I32 }
}

/// `room_to_own_position`, and `count_of` with `c = 1` and no position.
fn step_data(lens: TableAt, b: TableAt, c: i64, position: bool) -> (r: AffineData)
    requires
        b.at < i64::MAX,
    ensures
        c == 0 && position ==> r.den() == room_to_own_position(lens, b),
        c == 1 && !position ==> r.den() == count_of(lens, b),
{
    let mut terms: Vec<(i64, VarData)> = vec![(1, VarData::Dim(0))];
    if position {
        terms.push((-1, VarData::Dim(1)));
    }
    let linear = LinearData { constant: c, terms, stride_terms: Vec::new() };
    let words = vec![(1, table_data(lens, 0, 3)), (-1, table_data(b, 1, 3))];
    let r = AffineData { linear, words };
    proof {
        assert(r.den().words =~= seq![(1int, table(lens, 0, 3)), (-1int, table(b, 1, 3))]);
        assert(r.den().linear.stride_terms =~= Seq::empty());
        if position {
            assert(r.den().linear.terms =~= dims_lin(0, seq![(1int, 0nat), (-1int, 1nat)]).terms);
        } else {
            assert(r.den().linear.terms =~= dims_lin(1, seq![(1int, 0nat)]).terms);
        }
    }
    r
}

/// `l + k * w`.
pub(crate) fn one_word_data(l: LinearData, k: i64, w: WordData) -> (r: AffineData)
    ensures
        r.den() == (Affine { linear: l.den(), words: seq![(k as int, w.den())] }),
{
    let r = AffineData { linear: l, words: vec![(k, w)] };
    assert(r.den().words =~= seq![(k as int, w.den())]);
    r
}

// ---------------------------------------------------------------- Facts
/// The bounds of a fact over one coordinate, or over none.
// verus-lint: allow(no-new-open-spec): no bound or one
pub open spec fn fact_bounds(bound: Option<LinearData>) -> Seq<Linear> {
    match bound {
        Some(b) => seq![b.den()],
        None => Seq::empty(),
    }
}

/// The unguarded fact `c >= 0` over those bounds.
// verus-lint: allow(no-new-open-spec): a constant fact, compared whole
pub open spec fn plain_fact(bound: Option<LinearData>, c: Affine) -> MemAssert {
    MemAssert::AllHold {
        rank: fact_bounds(bound).len(),
        bounds: fact_bounds(bound),
        guards: Seq::empty(),
        conclusion: c,
    }
}

pub(crate) fn plain_fact_is(a: &AssertData, bound: &Option<LinearData>, c: &AffineData) -> (r: bool)
    ensures
        r ==> a.den() == plain_fact(*bound, c.den()),
{
    proof {
        reveal(AssertData::den);
    }
    match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            if !guards.is_empty() || !affine_eq(conclusion, c) {
                return false;
            }
            assert(affines_den(guards@) =~= Seq::empty());
            match bound {
                Some(b) => {
                    if *rank != 1 || bounds.len() != 1 || !linear_eq(&bounds[0], b) {
                        return false;
                    }
                    assert(linears_den(bounds@) =~= seq![b.den()]);
                    true
                },
                None => {
                    if *rank != 0 || !bounds.is_empty() {
                        return false;
                    }
                    assert(linears_den(bounds@) =~= Seq::empty());
                    true
                },
            }
        },
        _ => false,
    }
}

/// `pre` has the unguarded fact `c >= 0` over `bound`.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
pub(crate) fn plain_fact_in(
    pre: &Vec<AssertData>,
    bound: Option<LinearData>,
    c: AffineData,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> has_fact(pre@, plain_fact(bound, c.den())),
{  /* reveals */
    proof {
        reveal(has_fact);
    }
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
        decreases pre@.len() - i,
    {  /* reveals */
        proof {
            reveal(has_fact);
        }
        *steps = steps.saturating_add(1);
        if plain_fact_is(&pre[i], &bound, &c) {
            assert(pre@[i as int].den() == plain_fact(bound, c.den()));
            return true;
        }
        i += 1;
    }
    false
}

/// `c + k * coordinate d`.
pub(crate) fn one_dim(c: i64, k: i64, d: u64) -> (r: LinearData)
    ensures
        r.den() == dims_lin(c as int, seq![(k as int, d as nat)]),
{
    let r = LinearData { constant: c, terms: vec![(k, VarData::Dim(d))], stride_terms: Vec::new() };
    assert(r.den().terms =~= dims_lin(c as int, seq![(k as int, d as nat)]).terms);
    assert(r.den().stride_terms =~= Seq::empty());
    r
}

/// Some fact is `c >= 0` over the box `bounds` where `guards` hold.
#[allow(clippy::ptr_arg, reason = "the plan data holds a Vec, and its view is what the statements read")]
pub(crate) fn fact_in(
    pre: &Vec<AssertData>,
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    c: AffineData,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> has_fact(
            pre@,
            MemAssert::AllHold {
                rank: bounds@.len(),
                bounds: linears_den(bounds@),
                guards: affines_den(guards@),
                conclusion: c.den(),
            },
        ),
{
    let ghost want = MemAssert::AllHold {
        rank: bounds@.len(),
        bounds: linears_den(bounds@),
        guards: affines_den(guards@),
        conclusion: c.den(),
    };
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
            want == (MemAssert::AllHold {
                rank: bounds@.len(),
                bounds: linears_den(bounds@),
                guards: affines_den(guards@),
                conclusion: c.den(),
            }),
        decreases pre@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if let AssertData::AllHold { rank, bounds: bs, guards: gs, conclusion } = &pre[i] {
            if *rank == bounds.len() as u64 && affine_eq(conclusion, &c) && linears_eq(bs, &bounds)
                && affines_eq(gs, &guards) {
                proof {
                    assert(pre@[i as int].den() == want) by {
                        reveal(AssertData::den);
                    }
                    reveal(has_fact);
                }
                return true;
            }
        }
        i += 1;
    }
    false
}

/// The two guards that tie a token, coordinate 0, to its request, coordinate 1: the first token of
/// each request is entry `s` of `b`.
fn own_token_data(b: TableAt) -> (r: (AffineData, AffineData))
    requires
        b.at < i64::MAX,
    ensures
        forall|f: ReadForm|
            f.r.b == b ==> #[trigger] f.own_token()[0] == r.0.den() && f.own_token()[1]
                == r.1.den(),
{
    let x = one_word_data(one_dim(0, 1, 0), -1, table_data(b, 0, 1));
    let y = one_word_data(one_dim(-1, -1, 0), 1, table_data(b, 1, 1));
    (x, y)
}

/// The guard, if there is one.
// verus-lint: allow(no-new-open-spec): no guard or one
pub open spec fn one_or_none(more: Option<AffineData>) -> Seq<Affine> {
    match more {
        Some(g) => seq![g.den()],
        None => Seq::empty(),
    }
}

/// A fact over the live tokens, parameter `at.1`, and their requests, parameter `at.2`, where
/// `more` holds too; the first token of each request is entry `s` of `at.0`.
#[allow(clippy::ptr_arg, reason = "the plan data holds a Vec, and its view is what the statements read")]
pub(crate) fn tokens_fact_in(
    at: (TableAt, u64, u64),
    pre: &Vec<AssertData>,
    more: Option<AffineData>,
    c: AffineData,
    steps: &mut u64,
) -> (r: bool)
    requires
        at.0.at < i64::MAX,
    ensures
        r ==> forall|f: ReadForm|
            f.r.b == at.0 && f.token_count_param == at.1 && f.r.s == at.2 ==> has_fact(
                pre@,
                #[trigger] f.for_tokens(one_or_none(more), c.den()),
            ),
{
    let ghost m = one_or_none(more);
    let (a, b) = own_token_data(at.0);
    let mut guards = vec![a, b];
    if let Some(g) = more {
        guards.push(g);
    }
    let bounds = vec![param_data(1, at.1), param_data(1, at.2)];
    proof {
        assert(linears_den(bounds@) =~= seq![scaled_param(1, at.1), scaled_param(1, at.2)]);
        assert forall|f: ReadForm|
            f.r.b == at.0 && f.token_count_param == at.1 && f.r.s
                == at.2 implies #[trigger] f.for_tokens(m, c.den()) == (MemAssert::AllHold {
            rank: bounds@.len(),
            bounds: linears_den(bounds@),
            guards: affines_den(guards@),
            conclusion: c.den(),
        }) by {
            assert(f.own_token()[0] == a.den());
            assert(affines_den(guards@) =~= f.own_token() + m);
        }
    }
    fact_in(pre, bounds, guards, c, steps)
}

/// The numbers of a paged read, as data.
#[derive(Clone, Copy)]
pub(crate) struct ReadNumbers {
    /// Query starts, lengths.
    pub b: TableAt,
    pub lens: TableAt,
    /// Live requests, live tokens: parameters.
    pub s: u64,
    pub token_count_param: u64,
    /// Requests the facts cover, the longest length in positions.
    pub n: i64,
    pub l: i64,
}

/// The five facts, for at least `most` requests; the requests they cover. `x.n` is not read.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_all_facts(x: ReadNumbers, most: i64, pre: &Vec<AssertData>, steps: &mut u64) -> (r: Result<
    i64,
    &'static str,
>)
    requires
        x.b.at < i64::MAX,
    ensures
        r matches Ok(n) ==> most <= n && forall|f: ReadForm|
            #![trigger f.starts_low()]
            f.r.b == x.b && f.lens == x.lens && f.r.s == x.s && f.token_count_param
                == x.token_count_param && f.r.n == n && f.places() == x.l ==> {
                &&& has_fact(pre@, f.r.grows()) && has_fact(pre@, f.starts_low()) && has_fact(
                    pre@,
                    f.starts_end(),
                )
                &&& has_fact(pre@, f.len_high()) && has_fact(pre@, f.len_low())
            },
{
    let n = match find_starts_rise_fact(pre, x.b, most, steps) {
        Some(n) => n,
        None => return Err(READ_STARTS),
    };
    check_read_facts(
        ReadNumbers {
            b: x.b,
            lens: x.lens,
            s: x.s,
            token_count_param: x.token_count_param,
            n,
            l: x.l,
        },
        pre,
        steps,
    )?;
    proof {
        assert forall|f: ReadForm|
            #![trigger f.starts_low()]
            f.r.b == x.b && f.r.n == n implies has_fact(pre@, f.r.grows()) by {
            assert(f.r == TokenStarts { b: x.b, s: f.r.s, pp: f.r.pp, n: n as int });
        }
    }
    Ok(n)
}

/// The four facts beside `TokenStarts::grows`.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
pub(crate) fn check_read_facts(x: ReadNumbers, pre: &Vec<AssertData>, steps: &mut u64) -> (r:
    Result<(), &'static str>)
    requires
        x.b.at < i64::MAX,
    ensures
        r is Ok ==> forall|f: ReadForm|
            #![trigger f.starts_low()]
            f.r.b == x.b && f.lens == x.lens && f.r.s == x.s && f.token_count_param
                == x.token_count_param && f.r.n == x.n && f.places() == x.l ==> {
                &&& has_fact(pre@, f.starts_low()) && has_fact(pre@, f.starts_end())
                &&& has_fact(pre@, f.len_high()) && has_fact(pre@, f.len_low())
            },
{
    if !plain_fact_in(
        pre,
        None,
        one_word_data(const_data(0), -1, entry_data(x.b.buf, const_data(x.b.at))),
        steps,
    ) {
        return Err(READ_FIRST);
    }
    if !plain_fact_in(
        pre,
        None,
        one_word_data(
            param_data(-1, x.token_count_param),
            1,
            entry_data(x.b.buf, param_from_data(x.b.at, x.s)),
        ),
        steps,
    ) {
        return Err(READ_LAST);
    }
    if !plain_fact_in(
        pre,
        Some(const_data(x.n)),
        one_word_data(const_data(x.l), -1, table_data(x.lens, 0, 0)),
        steps,
    ) {
        return Err(READ_LONGEST);
    }
    let words =
        vec![(1, table_data(x.lens, 0, 0)), (-1, table_data(x.b, 1, 0)), (1, table_data(x.b, 0, 0))];
    let low = AffineData { linear: const_data(0), words };
    assert(low.den().words =~= seq![
        (1int, table(x.lens, 0, 0)),
        (-1int, table(x.b, 1, 0)),
        (1int, table(x.b, 0, 0)),
    ]);
    if !plain_fact_in(pre, Some(param_data(1, x.s)), low, steps) {
        return Err(READ_TOKENS);
    }
    Ok(())
}

// ---------------------------------------------------------------- The port
/// The pin is the port's first two guards, over its request bound.
pub fn pin_is(p: &PinData, v: &ViewData) -> (r: bool)
    requires
        v.guards@.len() >= 2,
        v.bounds@.len() == 6,
    ensures
        r ==> p.den() == (Pin {
            guards: seq![v.guards@[0].den(), v.guards@[1].den()],
            count: v.bounds@[3].den(),
        }),
{
    if p.guards.len() != 2 || !affine_eq(&p.guards[0], &v.guards[0]) || !affine_eq(
        &p.guards[1],
        &v.guards[1],
    ) || !linear_eq(&p.count, &v.bounds[3]) {
        return false;
    }
    assert(p.den().guards =~= seq![v.guards@[0].den(), v.guards@[1].den()]);
    true
}

/// The bounds of token, position, element and page: the parameter of the live token count, the
/// longest length, elements a cached position and pages a request.
fn check_sizes(v: &ViewData, items: &AffineData, pp: i64) -> (r: Result<
    (u64, i64, i64, i64),
    &'static str,
>)
    requires
        v.bounds@.len() == 6,
    ensures
        r matches Ok(x) ==> {
            &&& items.den() == (Affine { linear: scaled_param(1, x.0), words: Seq::empty() })
            &&& v.bounds@[0].den() == items.den().linear && v.bounds@[1].den() == lin_c(x.1 as int)
                && v.bounds@[2].den() == lin_c(x.2 as int)
            &&& v.bounds@[4].den() == lin_c(x.3 as int) && x.3 * pp == x.1
        },
{
    if !items.words.is_empty() || !linear_eq(&v.bounds[0], &items.linear) {
        return Err(READ_ITEMS);
    }
    let tokens = match param_of(&items.linear) {
        Some(p) => p,
        None => return Err(READ_ITEMS),
    };
    assert(items.den().words =~= Seq::empty());
    let (l, e, c) = (v.bounds[1].constant, v.bounds[2].constant, v.bounds[4].constant);
    if !check_is_constant_linear(&v.bounds[1], l as i128) || !check_is_constant_linear(
        &v.bounds[2],
        e as i128,
    ) || !check_is_constant_linear(&v.bounds[4], c as i128) {
        return Err(READ_PAGES);
    }
    match c.checked_mul(pp) {
        Some(x) if x == l => Ok((tokens, l, e, c)),
        _ => Err(READ_PAGES),
    }
}

/// How long a block is, and where the lengths lie, read off the fact that no block a token reads is
/// open: the fact whose third word is the token's entry of the table `closed`. This is a guess: the
/// callers compare both again, in the whole terms.
#[allow(clippy::ptr_arg, reason = "the plan data holds a Vec, and its view is what the statements read")]
fn read_block_ends(pre: &Vec<AssertData>, closed: TableAt, steps: &mut u64) -> (r: Option<
    (i64, TableAt),
>)
    ensures
        r matches Some(x) ==> x.0 >= 1,
{
    let mut i: usize = 0;
    while i < pre.len()
        decreases pre@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if let AssertData::AllHold { conclusion, .. } = &pre[i] {
            let ws = &conclusion.words;
            if ws.len() == 3 && ws[2].1.buffer.0 == closed.buf && ws[2].1.index.constant
                == closed.at && ws[2].0 < 0 && ws[2].0 > i64::MIN {
                return Some(
                    (-ws[2].0, TableAt { buf: ws[0].1.buffer.0, at: ws[0].1.index.constant }),
                );
            }
        }
        i += 1;
    }
    None
}

/// `member_guard` and `count_term`.
fn ends_data(lens: TableAt, b: TableAt, ends: &Option<ClosedAt>) -> (r: (AffineData, AffineData))
    requires
        b.at < i64::MAX,
    ensures
        r.0.den() == member_guard(lens, b, *ends) && r.1.den() == count_term(lens, b, *ends),
{
    match ends {
        None => (step_data(lens, b, 0, true), step_data(lens, b, 1, false)),
        Some(w) => (
            one_word_data(one_dim(-1, -1, 1), 1, table_data(w.closed, 0, 0)),
            one_word_data(const_data(0), 1, table_data(w.closed, 0, 0)),
        ),
    }
}

/// The read stops at the token's own position and its count is one more, or it stops at the last
/// closed block and counts them; and it is read at the token's request. Returns the table of the
/// lengths, and where the closed blocks are counted.
#[allow(clippy::ptr_arg, reason = "the plan data holds a Vec, and its view is what the statements read")]
fn check_position(p: &PortData, b: TableAt, pre: &Vec<AssertData>, steps: &mut u64) -> (r: Result<
    (TableAt, Option<ClosedAt>),
    &'static str,
>)
    requires
        b.at < i64::MAX,
        p.view.guards@.len() == 5,
        p.view.bounds@.len() == 6,
    ensures
        r matches Ok(x) ==> {
            let (g, c) = (p.view.guards@, p.view.bounds@[3].den());
            &&& g[2].den() == member_guard(x.0, b, x.1) && p.members.den() == count_term(
                x.0,
                b,
                x.1,
            )
            &&& x.1 matches Some(w) ==> w.block >= 2
            &&& p.pin matches Some(y) && y.den() == (Pin {
                guards: seq![g[0].den(), g[1].den()],
                count: c,
            })
        },
{
    let v = &p.view;
    if v.guards[2].words.is_empty() {
        return Err(READ_END_GUARD);
    }
    // The first word of guard 2: a request's length, or the closed blocks of a token, which is its
    // only one.

    let first = &v.guards[2].words[0].1;
    let table = TableAt { buf: first.buffer.0, at: first.index.constant };
    let (lens, ends) = if v.guards[2].words.len() == 1 {
        match read_block_ends(pre, table, steps) {
            Some((block, lens)) => {
                if block < 2 {
                    return Err(READ_ONE);
                }
                (lens, Some(ClosedAt { block, closed: table }))
            },
            None => return Err(READ_WHOLE),
        }
    } else {
        (table, None)
    };
    let (upto, members) = ends_data(lens, b, &ends);
    if !affine_eq(&v.guards[2], &upto) {
        return Err(READ_END_GUARD);
    }
    if !affine_eq(&p.members, &members) {
        return Err(READ_COUNT);
    }
    match &p.pin {
        Some(pin) if pin_is(pin, v) => Ok((lens, ends)),
        _ => Err(READ_PIN),
    }
}

/// The three facts on the word of the closed blocks: `at` is the query starts, the live tokens and
/// the live requests.
#[allow(clippy::ptr_arg, reason = "the plan data holds a Vec, and its view is what the statements read")]
fn check_ends_facts(
    at: (TableAt, u64, u64),
    lens: TableAt,
    w: &ClosedAt,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        at.0.at < i64::MAX,
        w.block >= 2,
    ensures
        r is Ok ==> forall|f: ReadForm|
            f.r.b == at.0 && f.token_count_param == at.1 && f.r.s == at.2 && f.lens == lens
                && f.ends == Some(*w) ==> #[trigger] f.ends_facts(pre@),
{
    let (b, k) = (at.0, w.block);
    if !plain_fact_in(
        pre,
        Some(param_data(1, at.1)),
        one_word_data(const_data(0), 1, table_data(w.closed, 0, 0)),
        steps,
    ) {
        return Err(READ_CLOSED_LOW);
    }
    let words =
        vec![(1, table_data(lens, 0, 1)), (-1, table_data(b, 1, 1)), (-k, table_data(w.closed, 0, 0))];
    let whole = AffineData { linear: one_dim(1, 1, 0), words };
    let ghost ws = seq![
        (1int, table(lens, 0, 1)),
        (-1int, table(b, 1, 1)),
        (-(k as int), table(w.closed, 0, 0)),
    ];
    assert(whole.den().words =~= ws);
    let ghost first = whole.den();
    if !tokens_fact_in(at, pre, None, whole, steps) {
        return Err(READ_WHOLE);
    }
    let words =
        vec![(-1, table_data(lens, 0, 1)), (1, table_data(b, 1, 1)), (k, table_data(w.closed, 0, 0))];
    let more = AffineData { linear: one_dim(k - 2, -1, 0), words };
    let ghost ws = seq![
        (-1int, table(lens, 0, 1)),
        (1int, table(b, 1, 1)),
        (k as int, table(w.closed, 0, 0)),
    ];
    assert(more.den().words =~= ws);
    let ghost second = more.den();
    if !tokens_fact_in(at, pre, None, more, steps) {
        return Err(READ_NONE_LEFT);
    }
    proof {
        assert forall|f: ReadForm|
            f.r.b == at.0 && f.token_count_param == at.1 && f.r.s == at.2 && f.lens == lens
                && f.ends == Some(*w) implies #[trigger] f.ends_facts(pre@) by {
            assert(f.whole_blocks(*w) == first && f.no_block_more(*w) == second);
            assert(has_fact(pre@, f.for_tokens(one_or_none(None), first)));
            assert(has_fact(pre@, f.for_tokens(one_or_none(None), second)));
            reveal(ReadForm::ends_facts);
        }
    }
    Ok(())
}

/// The port has the form, from what the check found in the data.
proof fn lemma_form(p: PortData, items: Affine, f: ReadForm)
    requires
        p.view.rank == 6 && p.view.bounds@.len() == 6 && p.view.guards@.len() == 5,
        items == (Affine { linear: scaled_param(1, f.token_count_param), words: Seq::empty() }),
        ({
            let (b, g) = (p.view.bounds@, p.view.guards@);
            &&& b[0].den() == items.linear && b[1].den() == lin_c(f.l) && b[2].den() == lin_c(f.e)
                && b[3].den() == scaled_param(1, f.r.s)
            &&& b[4].den() == lin_c(f.c) && b[5].den() == lin_c(f.r.pp)
            &&& g[0].den() == f.r.request_holds_token()[0] && g[1].den()
                == f.r.request_holds_token()[1] && g[2].den() == f.upto()
            &&& g[3].den() == f.r.splits()[0] && g[4].den() == f.r.splits()[1]
            &&& p.pin matches Some(x) && x.den() == (Pin {
                guards: seq![g[0].den(), g[1].den()],
                count: b[3].den(),
            })
        }),
        f.c * f.r.pp == f.l && f.r.pp > 0,
        p.members.den() == f.count(),
    ensures
        f.port(p.den(), items),
{
    lemma_shape(p.view, f.r);
    assert(f.pin().guards =~= seq![p.view.guards@[0].den(), p.view.guards@[1].den()]);
    reveal(ReadForm::port);
    reveal(ViewData::den);
}

/// The tables a paged read loads and how it splits a position.
struct ReadTables {
    /// The parameter of the live request count.
    s: u64,
    /// Positions a page.
    pp: i64,
    /// The query starts and the lengths.
    b: TableAt,
    lens: TableAt,
    /// Where the closed blocks are counted, if a cached position of a page is one.
    ends: Option<ClosedAt>,
}

/// The guards, the count and the pin have the form, for the tables they load.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_tables(p: &PortData, pre: &Vec<AssertData>, ps: &Vec<Ivl>, steps: &mut u64) -> (r: Result<
    ReadTables,
    &'static str,
>)
    ensures
        r matches Ok(x) ==> {
            let (b, g) = (p.view.bounds@, p.view.guards@);
            let t = TokenStarts { b: x.b, s: x.s, pp: x.pp as int, n: 0 };
            &&& x.b.at < i64::MAX
            &&& p.view.rank == 6 && b.len() == 6 && g.len() == 5 && x.pp > 0 && x.s < ps@.len()
                && ps@[x.s as int].0 >= 0
            &&& b[3].den() == scaled_param(1, x.s) && b[5].den() == lin_c(x.pp as int)
            &&& g[0].den() == t.request_holds_token()[0] && g[1].den() == t.request_holds_token()[1]
                && g[2].den() == member_guard(x.lens, x.b, x.ends)
            &&& g[3].den() == t.splits()[0] && g[4].den() == t.splits()[1]
            &&& p.members.den() == count_term(x.lens, x.b, x.ends) && (x.ends matches Some(w)
                ==> w.block >= 2)
            &&& p.pin matches Some(q) && q.den() == (Pin {
                guards: seq![g[0].den(), g[1].den()],
                count: b[3].den(),
            })
        },
{
    let v = &p.view;
    let (s, pp) = match read_box_bounds(v) {
        Some(x) => x,
        None => return Err(READ_BOUNDS),
    };
    if s >= ps.len() as u64 || ps[s as usize].0 < 0 {
        return Err(READ_BOUNDS);
    }
    let b = match read_request_guards(&v.guards) {
        Some(b) => b,
        None => return Err(READ_REQUEST),
    };
    if v.guards.len() != 5 {
        return Err(READ_REQUEST);
    }
    if !split_is(&v.guards[3], 1, pp) || !split_is(&v.guards[4], -1, pp) {
        return Err(READ_SPLIT);
    }
    let (lens, ends) = check_position(p, b, pre, steps)?;
    Ok(ReadTables { s, pp, b, lens, ends })
}

/// The facts, one by one.
pub(crate) proof fn lemma_form_facts(pre: Seq<AssertData>, ps: Seq<Ivl>, f: ReadForm)
    requires
        has_fact(pre, f.r.grows()) && has_fact(pre, f.starts_low()) && has_fact(
            pre,
            f.starts_end(),
        ),
        has_fact(pre, f.len_high()) && has_fact(pre, f.len_low()) && f.ends_facts(pre),
        f.r.s < ps.len() && f.token_count_param < ps.len() && 0 <= ps[f.r.s as int].0
            && ps[f.r.s as int].1 <= f.r.n,
    ensures
        f.facts(pre, ps),
{
    reveal(ReadForm::facts);
}

/// What a paged read's data says, all but how many requests its facts cover.
struct ReadParts {
    t: ReadTables,
    /// The parameter of the live token count, and the longest length.
    token_count_param: u64,
    l: i64,
    /// Elements a cached position and pages a request.
    e: i64,
    c: i64,
}

impl ReadParts {
    /// The form, for facts that cover `n` requests.
    spec fn form(self, n: int) -> ReadForm {
        let r = TokenStarts { b: self.t.b, s: self.t.s, pp: self.t.pp as int, n };
        ReadForm {
            r,
            lens: self.t.lens,
            token_count_param: self.token_count_param,
            l: self.l as int,
            e: self.e as int,
            c: self.c as int,
            ends: self.t.ends,
        }
    }
}

/// The port has the form.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_parts(
    p: &PortData,
    items: &AffineData,
    pre: &Vec<AssertData>,
    ps: &Vec<Ivl>,
    steps: &mut u64,
) -> (r: Result<ReadParts, &'static str>)
    ensures
        r matches Ok(x) ==> {
            &&& x.t.b.at < i64::MAX && (x.t.ends matches Some(w) ==> w.block >= 2)
            &&& x.t.s < ps@.len() && ps@[x.t.s as int].0 >= 0 && x.token_count_param < ps@.len()
            &&& forall|n: int| #[trigger] x.form(n).port(p.den(), items.den())
        },
{
    let t = check_tables(p, pre, ps, steps)?;
    let (tokens, l, e, c) = check_sizes(&p.view, items, t.pp)?;
    if tokens >= ps.len() as u64 {
        return Err(READ_ITEMS);
    }
    let x = ReadParts { t, token_count_param: tokens, l, e, c };
    proof {
        assert forall|n: int| #[trigger] x.form(n).port(p.den(), items.den()) by {
            lemma_form(*p, items.den(), x.form(n));
        }
    }
    Ok(x)
}

/// What a paged read says: its form, for facts that cover `n` requests.
pub struct PagedReadData {
    /// The query starts.
    pub b: TableAt,
    /// The lengths.
    pub lens: TableAt,
    /// The parameter of the live request count.
    pub s: u64,
    /// The parameter of the live token count.
    pub token_count_param: u64,
    /// Positions a page.
    pub pp: i64,
    /// The most members of a token: the longest length, or how many blocks it has.
    pub l: i64,
    /// Elements a cached position.
    pub e: i64,
    /// Pages a request.
    pub c: i64,
    /// The requests the facts cover.
    pub n: i64,
    /// Where the closed blocks are counted; `None`: every position has a cached one of its own.
    pub ends: Option<ClosedAt>,
}

impl PagedReadData {
    /// The form.
    // verus-lint: allow(no-new-open-spec): the ghost form of these numbers
    pub open spec fn form(self) -> ReadForm {
        let r = TokenStarts { b: self.b, s: self.s, pp: self.pp as int, n: self.n as int };
        ReadForm {
            r,
            lens: self.lens,
            token_count_param: self.token_count_param,
            l: self.l as int,
            e: self.e as int,
            c: self.c as int,
            ends: self.ends,
        }
    }
}

/// **The check of a paged read's form**: the port has it, with the numbers that come back, and the
/// facts of the read stand in the list `pre`.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
pub fn find_read(
    p: &PortData,
    items: &AffineData,
    pre: &Vec<AssertData>,
    ps: &Vec<Ivl>,
    steps: &mut u64,
) -> (r: Result<PagedReadData, &'static str>)
    ensures
        r matches Ok(x) ==> x.form().port(p.den(), items.den()) && x.form().facts(pre@, ps@),
{
    let x = check_parts(p, items, pre, ps, steps)?;
    let (b, lens, s, ends) = (x.t.b, x.t.lens, x.t.s, x.t.ends);
    assert(s < ps.len());  // so `s` is an index of this machine's word
    let most = ps[s as usize].1;
    let mut places = x.l;
    if let Some(w) = &ends {
        check_ends_facts((b, x.token_count_param, s), lens, w, pre, steps)?;
        places =
        match w.block.checked_mul(x.l) {
            Some(y) => y,
            None => return Err(READ_PAGES),
        };
    }
    let n = check_all_facts(
        ReadNumbers { b, lens, s, token_count_param: x.token_count_param, n: 0, l: places },
        most,
        pre,
        steps,
    )?;
    let y = PagedReadData {
        b,
        lens,
        s,
        token_count_param: x.token_count_param,
        pp: x.t.pp,
        l: x.l,
        e: x.e,
        c: x.c,
        n,
        ends,
    };
    proof {
        let f = x.form(n as int);
        assert(f == y.form());
        assert(f.port(p.den(), items.den()));
        assert(f.places() == places);
        assert(has_fact(pre@, f.starts_low()));
        assert(f.ends_facts(pre@)) by {
            reveal(ReadForm::ends_facts);
        }
        lemma_form_facts(pre@, ps@, f);
    }
    Ok(y)
}

} // verus!
