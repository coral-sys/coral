//! The executable check of a read through a window (`window_read::WindowReadForm`): the port and
//! its name are the read, term by term, the unit's first event has its facts, one of which loads
//! the query starts, and the unit writes no word that the port loads. It reads the numbers off the
//! port, builds the terms they give, and compares; a term in another form is refused with the
//! cause.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::request_tokens::*;
use crate::paged_read::*;
use crate::read_check::*;
use crate::read_points::*;
use crate::window_read::*;
use crate::unit_port::*;
use crate::words::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_plan_analysis::ranges::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Why a read through a window is refused, beside the causes of a paged read: each a fixed phrase,
/// asserted by its test.
pub const WINDOW_END_GUARD: &'static str =
    "a read behind a window does not go from the token's first position up to its own";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_COUNT: &'static str =
    "a read behind a window does not count its members from the token's first position to its own";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_SPLIT: &'static str =
    "a read behind a window does not count its pages from the request's first page";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_LISTED: &'static str =
    "a read behind a window does not say that a member's place is one that its request lists";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_NAME: &'static str =
    "a read behind a window does not name a member by the token's first position plus its number";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_SIZE: &'static str =
    "the window, elements or table entries of a read behind a window are not numbers, or the window is empty";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_LONGEST: &'static str = "no fact bounds the requests' lengths";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_FIRST: &'static str =
    "no fact says that every live request's first page is 0 or more";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_LOW: &'static str =
    "no fact says that every live token's first position is 0 or more";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_FITS: &'static str =
    "no fact says that the pages a request still lists fit its table entries";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_COUNTED: &'static str =
    "no fact says that a request lists every position from its first page up to its length";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_LEFT: &'static str =
    "no fact says that no token reads a position before its request's first page";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_MOST: &'static str =
    "no fact says that no token reads more positions than the window";

/// See `WINDOW_END_GUARD`.
pub const WINDOW_READ_LEAST: &'static str =
    "no fact says that a token whose first position is not 0 reads a whole window";

// ---------------------------------------------------------------- The terms, as data
/// `t - j`, for coordinates 0 and 1.
fn token_less_member() -> (r: LinearData)
    ensures
        r.den() == dims_lin(0, seq![(1, 0), (-1, 1)]),
{
    let r = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Dim(0)), (-1, VarData::Dim(1))],
        stride_terms: Vec::new(),
    };
    assert(r.den().terms =~= dims_lin(0, seq![(1, 0), (-1, 1)]).terms);
    assert(r.den().stride_terms =~= Seq::empty());
    r
}

/// `a * j + b * p + c * r`, for coordinates 1, 4 and 5.
fn split_data(a: i64, b: i64, c: i64) -> (r: LinearData)
    ensures
        r.den() == dims_lin(0, seq![(a as int, 1), (b as int, 4), (c as int, 5)]),
{
    let r = LinearData {
        constant: 0,
        terms: vec![(a, VarData::Dim(1)), (b, VarData::Dim(4)), (c, VarData::Dim(5))],
        stride_terms: Vec::new(),
    };
    assert(r.den().terms =~= dims_lin(0, seq![(a as int, 1), (b as int, 4), (c as int, 5)]).terms);
    assert(r.den().stride_terms =~= Seq::empty());
    r
}

/// `a * p - r - 1`, for coordinates 4 and 5.
pub(crate) fn place_data(a: i64) -> (r: LinearData)
    ensures
        r.den() == dims_lin(-1, seq![(a as int, 4), (-1, 5)]),
{
    let r = LinearData {
        constant: -1,
        terms: vec![(a, VarData::Dim(4)), (-1, VarData::Dim(5))],
        stride_terms: Vec::new(),
    };
    assert(r.den().terms =~= dims_lin(-1, seq![(a as int, 4), (-1, 5)]).terms);
    assert(r.den().stride_terms =~= Seq::empty());
    r
}

/// The tables and numbers of a read through a window.
#[derive(Clone, Copy)]
pub struct WindowReadData {
    /// The query starts.
    pub b: TableAt,
    /// The lengths.
    pub lens: TableAt,
    /// The first page of each request.
    pub first: TableAt,
    /// The first position of each token.
    pub low: TableAt,
    /// How many positions each request lists.
    pub listed: TableAt,
    /// The parameter of the live request count.
    pub s: u64,
    /// The parameter of the live token count.
    pub token_count_param: u64,
    /// Positions a page.
    pub pp: i64,
    /// The most members a token has.
    pub window: i64,
    /// Elements a cached position.
    pub e: i64,
    /// Table entries a request.
    pub c: i64,
}

impl WindowReadData {
    /// The form, for facts on the query starts and the lengths that cover `n` requests and lengths
    /// up to `l`.
    // verus-lint: allow(no-new-open-spec): the ghost form of these numbers
    pub open spec fn form(self, n: int, l: int) -> WindowReadForm {
        let r = TokenStarts { b: self.b, s: self.s, pp: self.pp as int, n };
        let f = ReadForm {
            r,
            lens: self.lens,
            token_count_param: self.token_count_param,
            l,
            e: self.e as int,
            c: self.c as int,
            ends: None,
        };
        WindowReadForm {
            f,
            first: self.first,
            low: self.low,
            listed: self.listed,
            window: self.window as int,
        }
    }

    /// The numbers from which the terms are built without an overflow.
    // verus-lint: allow(no-new-open-spec): three comparisons
    pub open spec fn sized(self) -> bool {
        self.b.at < i64::MAX && self.pp >= 1 && self.window >= 1
    }

    /// `k * (len[s] - T[s+1] - low[t])`, plus a linear part: request `s` is coordinate `d`.
    fn kept_data(self, linear: LinearData, k: i8, d: u64) -> (r: AffineData)
        requires
            self.sized(),
            k == 1 || k == -1,
        ensures
            k == 1 ==> r.den() == (Affine {
                linear: linear.den(),
                words: self.form(0, 0).kept_words(d as nat),
            }),
            k == -1 ==> r.den() == (Affine {
                linear: linear.den(),
                words: seq![
                    (-1int, table(self.lens, 0, d as nat)),
                    (1int, table(self.b, 1, d as nat)),
                    (1int, table(self.low, 0, 0)),
                ],
            }),
    {
        let k = k as i64;
        let words =
            vec![(k, table_data(self.lens, 0, d)), (-k, table_data(self.b, 1, d)), (-k, table_data(self.low, 0, 0))];
        let r = AffineData { linear, words };
        proof {
            let (a, b, c) = (
                table(self.lens, 0, d as nat),
                table(self.b, 1, d as nat),
                table(self.low, 0, 0),
            );
            assert(r.den().words =~= seq![(k as int, a), (-(k as int), b), (-(k as int), c)]);
        }
        r
    }

    /// `k * (low[t] - pp * first[s])`, plus a linear part: request `s` is coordinate `d`.
    pub(crate) fn past_data(self, linear: LinearData, k: i8, d: u64) -> (r: AffineData)
        requires
            self.sized(),
            k == 1 || k == -1,
        ensures
            r.den() == (Affine {
                linear: linear.den(),
                words: seq![
                    (k as int, table(self.low, 0, 0)),
                    (
                        if k == 1 {
                            -(self.pp as int)
                        } else {
                            self.pp as int
                        },
                        table(self.first, 0, d as nat),
                    ),
                ],
            }),
    {
        let kp = if k == 1 {
            -self.pp
        } else {
            self.pp
        };
        let r = AffineData {
            linear,
            words: vec![(k as i64, table_data(self.low, 0, 0)), (kp, table_data(self.first, 0, d))],
        };
        assert(r.den().words =~= seq![
            (k as int, table(self.low, 0, 0)),
            (kp as int, table(self.first, 0, d as nat)),
        ]);
        r
    }
}

// ---------------------------------------------------------------- Facts
/// A bound of every length that some fact states over the first `n` requests.
fn find_longest(pre: &Vec<AssertData>, lens: TableAt, n: i64, steps: &mut u64) -> (r: Option<i64>) {
    let mut i: usize = 0;
    while i < pre.len()
        decreases pre@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if let AssertData::AllHold { conclusion, .. } = &pre[i] {
            let l = conclusion.linear.constant;
            if plain_fact_is(
                &pre[i],
                &Some(const_data(n)),
                &one_word_data(const_data(l), -1, table_data(lens, 0, 0)),
            ) {
                return Some(l);
            }
        }
        i += 1;
    }
    None
}

/// The facts on the query starts and the lengths: how many requests they cover, and the longest
/// length.
pub(crate) fn find_read_facts(
    x: &WindowReadData,
    pre: &Vec<AssertData>,
    ps: &Vec<Ivl>,
    steps: &mut u64,
) -> (r: Result<(i64, i64), &'static str>)
    requires
        x.sized(),
        x.s < ps@.len() && x.token_count_param < ps@.len() && ps@[x.s as int].0 >= 0,
    ensures
        r matches Ok(y) ==> x.form(y.0 as int, y.1 as int).f.facts(pre@, ps@),
{
    assert(x.s < ps.len());  // so `s` is an index of this machine's word
    let most = ps[x.s as usize].1;
    let n = match find_starts_rise_fact(pre, x.b, most, steps) {
        Some(n) => n,
        None => return Err(READ_STARTS),
    };
    let l = match find_longest(pre, x.lens, n, steps) {
        Some(l) => l,
        None => return Err(WINDOW_READ_LONGEST),
    };
    check_read_facts(
        ReadNumbers { b: x.b, lens: x.lens, s: x.s, token_count_param: x.token_count_param, n, l },
        pre,
        steps,
    )?;
    proof {
        let f = x.form(n as int, l as int).f;
        assert(has_fact(pre@, f.starts_low()));
        assert(f.r == TokenStarts { b: x.b, s: x.s, pp: x.pp as int, n: n as int });
        assert(has_fact(pre@, f.r.grows()));
        reveal(ReadForm::ends_facts);
        lemma_form_facts(pre@, ps@, f);
    }
    Ok((n, l))
}

/// The four facts of [`check_words_facts`].
// verus-lint: allow(no-new-open-spec): the group's read has the same four facts
#[verifier::opaque]
pub(crate) open spec fn words_facts(x: WindowReadData, pre: Seq<AssertData>) -> bool {
    let f = x.form(0, 0);
    has_fact(pre, f.first_low()) && has_fact(pre, f.low_low()) && has_fact(pre, f.fits())
        && has_fact(pre, f.lists_all())
}

/// The three facts of [`check_window_facts`].
#[verifier::opaque]
spec fn window_facts(x: WindowReadData, pre: Seq<AssertData>) -> bool {
    let f = x.form(0, 0);
    &&& has_fact(pre, f.f.for_tokens(Seq::empty(), f.past_first())) && has_fact(
        pre,
        f.f.for_tokens(Seq::empty(), f.at_most()),
    )
    &&& has_fact(pre, f.f.for_tokens(seq![f.moved()], f.at_least()))
}

/// The facts on each request's first page and each token's first position alone, that the listed
/// pages fit, and that every position on them is listed.
pub(crate) fn check_words_facts(x: &WindowReadData, pre: &Vec<AssertData>, steps: &mut u64) -> (r:
    Result<(), &'static str>)
    requires
        x.sized(),
    ensures
        r is Ok ==> words_facts(*x, pre@),
{
    let (of_request, of_token) = (
        vec![param_data(1, x.s)],
        vec![param_data(1, x.token_count_param)],
    );
    let none: Vec<AffineData> = Vec::new();
    proof {
        assert(linears_den(of_request@) =~= seq![scaled_param(1, x.s)] && linears_den(of_token@)
            =~= seq![scaled_param(1, x.token_count_param)]);
        assert(affines_den(none@) =~= Seq::empty());
    }
    let first = fact_in(
        pre,
        of_request,
        none,
        one_word_data(const_data(0), 1, table_data(x.first, 0, 0)),
        steps,
    );
    if !first {
        return Err(WINDOW_READ_FIRST);
    }
    let none: Vec<AffineData> = Vec::new();
    assert(affines_den(none@) =~= Seq::empty());
    if !fact_in(
        pre,
        of_token,
        none,
        one_word_data(const_data(0), 1, table_data(x.low, 0, 0)),
        steps,
    ) {
        return Err(WINDOW_READ_LOW);
    }
    let room = match x.c.checked_mul(x.pp) {
        Some(room) => room,
        None => return Err(WINDOW_READ_FITS),
    };
    let fits = AffineData {
        linear: const_data(room),
        words: vec![(-1, table_data(x.lens, 0, 0)), (x.pp, table_data(x.first, 0, 0))],
    };
    let of_request = vec![param_data(1, x.s)];
    let none: Vec<AffineData> = Vec::new();
    proof {
        assert(affines_den(none@) =~= Seq::empty());
        assert(linears_den(of_request@) =~= seq![scaled_param(1, x.s)]);
        assert(fits.den().words =~= seq![
            (-1int, table(x.lens, 0, 0)),
            (x.pp as int, table(x.first, 0, 0)),
        ]);
    }
    if !fact_in(pre, of_request, none, fits, steps) {
        return Err(WINDOW_READ_FITS);
    }
    let words =
        vec![(1, table_data(x.listed, 0, 0)), (-1, table_data(x.lens, 0, 0)), (x.pp, table_data(x.first, 0, 0))];
    let lists = AffineData { linear: const_data(0), words };
    let of_request = vec![param_data(1, x.s)];
    let none: Vec<AffineData> = Vec::new();
    proof {
        assert(affines_den(none@) =~= Seq::empty());
        assert(linears_den(of_request@) =~= seq![scaled_param(1, x.s)]);
        assert(lists.den().words =~= seq![
            (1int, table(x.listed, 0, 0)),
            (-1int, table(x.lens, 0, 0)),
            (x.pp as int, table(x.first, 0, 0)),
        ]);
    }
    let counted = fact_in(pre, of_request, none, lists, steps);
    if !counted {
        return Err(WINDOW_READ_COUNTED);
    }
    proof {
        reveal(words_facts);
    }
    Ok(())
}

/// The three facts over the tokens and their requests.
fn check_window_facts(x: &WindowReadData, pre: &Vec<AssertData>, steps: &mut u64) -> (r: Result<
    (),
    &'static str,
>)
    requires
        x.sized(),
    ensures
        r is Ok ==> window_facts(*x, pre@),
{
    let there = tokens_fact_in(
        (x.b, x.token_count_param, x.s),
        pre,
        None,
        x.past_data(const_data(0), 1, 1),
        steps,
    );
    if !there {
        return Err(WINDOW_READ_LEFT);
    }
    if !tokens_fact_in(
        (x.b, x.token_count_param, x.s),
        pre,
        None,
        x.kept_data(one_dim(x.window - 1, -1, 0), -1, 1),
        steps,
    ) {
        return Err(WINDOW_READ_MOST);
    }
    let moved = one_word_data(const_data(-1), 1, table_data(x.low, 0, 0));
    let whole = tokens_fact_in(
        (x.b, x.token_count_param, x.s),
        pre,
        Some(moved),
        x.kept_data(one_dim(1 - x.window, 1, 0), 1, 1),
        steps,
    );
    if !whole {
        return Err(WINDOW_READ_LEAST);
    }
    proof {
        reveal(window_facts);
    }
    Ok(())
}

// ---------------------------------------------------------------- The port
/// The table that a word loads, at the word its index starts from.
pub(crate) fn table_of(w: &(i64, WordData)) -> (r: TableAt) {
    TableAt { buf: w.1.buffer.0, at: w.1.index.constant }
}

/// The numbers of the box: elements, window and table entries, and the parameter of the tokens.
pub(crate) fn read_box(v: &ViewData, items: &AffineData) -> (r: Result<
    (u64, i64, i64, i64),
    &'static str,
>)
    requires
        v.bounds@.len() == 6,
    ensures
        r matches Ok(x) ==> {
            &&& items.den() == (Affine { linear: scaled_param(1, x.0), words: Seq::empty() })
                && v.bounds@[0].den() == items.den().linear
            &&& v.bounds@[1].den() == lin_c(x.1 as int) && v.bounds@[2].den() == lin_c(x.2 as int)
                && v.bounds@[4].den() == lin_c(x.3 as int)
            &&& x.1 >= 1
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
    let (w, e, c) = (v.bounds[1].constant, v.bounds[2].constant, v.bounds[4].constant);
    if w < 1 || !check_is_constant_linear(&v.bounds[1], w as i128) || !check_is_constant_linear(
        &v.bounds[2],
        e as i128,
    ) || !check_is_constant_linear(&v.bounds[4], c as i128) {
        return Err(WINDOW_READ_SIZE);
    }
    Ok((tokens, w, e, c))
}

/// The box of the view, and its first two guards.
// verus-lint: allow(no-new-open-spec): the group's read has the same box
#[verifier::opaque]
pub(crate) open spec fn box_ok(x: WindowReadData, v: ViewData, items: Affine) -> bool {
    let f = x.form(0, 0);
    &&& items == (Affine { linear: scaled_param(1, x.token_count_param), words: Seq::empty() })
    &&& v.rank == 6 && v.bounds@.len() == 6 && v.guards@.len() == 6
    &&& linears_den(v.bounds@) == seq![
        items.linear,
        lin_c(f.window),
        lin_c(f.f.e),
        scaled_param(1, x.s),
        lin_c(f.f.c),
        lin_c(f.f.r.pp),
    ]
    &&& v.guards@[0].den() == f.f.r.request_holds_token()[0] && v.guards@[1].den()
        == f.f.r.request_holds_token()[1]
}

/// The other four guards, and the count.
#[verifier::opaque]
spec fn terms_ok(x: WindowReadData, p: PortData) -> bool {
    let (g, f) = (p.view.guards@, x.form(0, 0));
    &&& g[2].den() == f.upto() && g[3].den() == f.splits()[0] && g[4].den() == f.splits()[1]
        && g[5].den() == f.on_list()
    &&& p.members.den() == f.count()
}

/// The pin of the port and of its name is the view's first two guards, and the name says a member's
/// position.
// verus-lint: allow(no-new-open-spec): the group's read has the same name
#[verifier::opaque]
pub(crate) open spec fn name_ok(x: WindowReadData, p: PortData, t: TargetData) -> bool {
    let pin = Pin {
        guards: seq![p.view.guards@[0].den(), p.view.guards@[1].den()],
        count: p.view.bounds@[3].den(),
    };
    &&& p.den().pin == pinned(pin) && t.den().pin == pinned(pin)
    &&& t.den().index == x.form(0, 0).position() && t.den().group.words.len() == 0
        && t.den().element.words.len() == 0
}

/// The numbers and tables that the port names; nothing of its form but the box, the pin's guards
/// and the sizes.
fn read_window_numbers(p: &PortData, items: &AffineData, ps: &Vec<Ivl>) -> (r: Result<
    WindowReadData,
    &'static str,
>)
    ensures
        r matches Ok(x) ==> {
            &&& x.sized() && x.s < ps@.len() && x.token_count_param < ps@.len() && ps@[x.s as int].0
                >= 0
            &&& p.view.bounds@.len() == 6 && p.view.guards@.len() == 6 && box_ok(
                x,
                p.view,
                items.den(),
            )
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
    let (tokens, window, e, c) = read_box(v, items)?;
    if tokens >= ps.len() as u64 {
        return Err(READ_ITEMS);
    }
    if v.guards.len() != 6 || v.guards[5].words.len() != 1 {
        return Err(WINDOW_READ_LISTED);
    }
    if v.guards[2].words.len() != 3 {
        return Err(WINDOW_END_GUARD);
    }
    if v.guards[3].words.len() != 2 {
        return Err(WINDOW_READ_SPLIT);
    }
    let (lens, low, first) = (
        table_of(&v.guards[2].words[0]),
        table_of(&v.guards[2].words[2]),
        table_of(&v.guards[3].words[1]),
    );
    let listed = table_of(&v.guards[5].words[0]);
    let x = WindowReadData {
        b,
        lens,
        first,
        low,
        listed,
        s,
        token_count_param: tokens,
        pp,
        window,
        e,
        c,
    };
    proof {
        let f = x.form(0, 0);
        assert(f.f.r == TokenStarts { b, s, pp: pp as int, n: 0 });
        assert(linears_den(v.bounds@) =~= seq![
            items.den().linear,
            lin_c(f.window),
            lin_c(f.f.e),
            scaled_param(1, x.s),
            lin_c(f.f.c),
            lin_c(f.f.r.pp),
        ]);
        reveal(box_ok);
    }
    Ok(x)
}

/// The two halves of the split.
pub(crate) fn check_page_split(p: &PortData, x: &WindowReadData) -> (r: bool)
    requires
        x.sized(),
        p.view.guards@.len() == 6,
    ensures
        r ==> p.view.guards@[3].den() == x.form(0, 0).splits()[0] && p.view.guards@[4].den()
            == x.form(0, 0).splits()[1],
{
    let v = &p.view;
    affine_eq(&v.guards[3], &x.past_data(split_data(1, -x.pp, -1), 1, 3)) && affine_eq(
        &v.guards[4],
        &x.past_data(split_data(-1, x.pp, 1), -1, 3),
    )
}

/// The four guards of a token's positions and pages, and its count.
fn check_window_read_terms(p: &PortData, x: &WindowReadData) -> (r: Result<(), &'static str>)
    requires
        x.sized(),
        p.view.guards@.len() == 6,
    ensures
        r is Ok ==> terms_ok(*x, *p),
{
    if !affine_eq(&p.view.guards[2], &x.kept_data(token_less_member(), 1, 3)) {
        return Err(WINDOW_END_GUARD);
    }
    if !affine_eq(&p.members, &x.kept_data(one_dim(1, 1, 0), 1, 3)) {
        return Err(WINDOW_READ_COUNT);
    }
    if !check_page_split(p, x) {
        return Err(WINDOW_READ_SPLIT);
    }
    let on_list = one_word_data(place_data(-x.pp), 1, table_data(x.listed, 0, 3));
    let listed = affine_eq(&p.view.guards[5], &on_list);
    if !listed {
        return Err(WINDOW_READ_LISTED);
    }
    proof {
        reveal(terms_ok);
    }
    Ok(())
}

/// The pin finds the token's request, for the count and for the name, and the name says the
/// member's position.
pub(crate) fn check_window_read_name(p: &PortData, t: &TargetData, x: &WindowReadData) -> (r:
    Result<(), &'static str>)
    requires
        x.sized(),
        p.view.guards@.len() == 6 && p.view.bounds@.len() == 6,
    ensures
        r is Ok ==> name_ok(*x, *p, *t),
{
    match &p.pin {
        Some(q) if pin_is(q, &p.view) => {},
        _ => return Err(READ_PIN),
    }
    match &t.pin {
        Some(q) if pin_is(q, &p.view) => {},
        _ => return Err(READ_NAME),
    }
    if !t.group.words.is_empty() || !t.element.words.is_empty() {
        return Err(READ_NAME);
    }
    let position = one_word_data(one_dim(0, 1, 1), 1, table_data(x.low, 0, 0));
    let named = affine_eq(&t.index, &position);
    if !named {
        return Err(WINDOW_READ_NAME);
    }
    proof {
        reveal(name_ok);
    }
    Ok(())
}

/// The port and its name have the form, from what the check found in the data. The form says
/// nothing of the facts' numbers.
proof fn lemma_slid_form(
    p: PortData,
    t: TargetData,
    items: Affine,
    x: WindowReadData,
    n: int,
    l: int,
)
    requires
        x.sized(),
        box_ok(x, p.view, items) && terms_ok(x, p) && name_ok(x, p, t),
    ensures
        x.form(n, l).port(p.den(), t.den(), items),
{
    reveal(box_ok);
    reveal(terms_ok);
    reveal(name_ok);
    let (f, v) = (x.form(n, l), p.view);
    lemma_form_numbers(x, n, l);
    assert(f.shape(v.den(), items)) by {
        reveal(ViewData::den);
        assert(v.den().guards =~= seq![
            f.f.r.request_holds_token()[0],
            f.f.r.request_holds_token()[1],
            f.upto(),
            f.splits()[0],
            f.splits()[1],
            f.on_list(),
        ]);
        reveal(WindowReadForm::shape);
    }
    assert(linears_den(v.bounds@)[3] == v.bounds@[3].den());
    assert(f.f.pin().guards =~= seq![v.guards@[0].den(), v.guards@[1].den()]);
    reveal(WindowReadForm::port);
}

/// The terms of the form do not depend on the facts' numbers.
pub(crate) proof fn lemma_form_numbers(x: WindowReadData, n: int, l: int)
    ensures
        ({
            let (f, g) = (x.form(0, 0), x.form(n, l));
            &&& g.upto() == f.upto() && g.splits() == f.splits() && g.count() == f.count()
                && g.position() == f.position() && g.on_list() == f.on_list()
            &&& g.f.r.request_holds_token() == f.f.r.request_holds_token()
        }),
{
}

/// The facts of the form, from those of its two halves.
proof fn lemma_slid_facts(pre: Seq<AssertData>, ps: Seq<Ivl>, x: WindowReadData, n: int, l: int)
    requires
        x.form(n, l).f.facts(pre, ps),
        words_facts(x, pre) && window_facts(x, pre),
    ensures
        x.form(n, l).facts(pre, ps),
{
    reveal(words_facts);
    reveal(window_facts);
    let (f, g) = (x.form(0, 0), x.form(n, l));
    assert(g.first_low() == f.first_low() && g.low_low() == f.low_low() && g.fits() == f.fits()
        && g.lists_all() == f.lists_all());
    assert(g.f.own_token() == f.f.own_token() && g.past_first() == f.past_first() && g.at_most()
        == f.at_most() && g.at_least() == f.at_least());
    reveal(WindowReadForm::facts);
}

/// **The check of a read through a window**, sound: port `p` with its name is the read of the
/// tokens `items`, and the entry facts `pre` pin each token's first position to the start of its
/// window (`lemma_window_read_count`). It gives the read, how many requests the facts cover, and
/// the longest length.
pub fn find_window_read(
    p: &PortData,
    t: &TargetData,
    items: &AffineData,
    pre: &Vec<AssertData>,
    ps: &Vec<Ivl>,
    steps: &mut u64,
) -> (r: Result<(WindowReadData, i64, i64), &'static str>)
    ensures
        r matches Ok(y) ==> {
            let x = y.0.form(y.1 as int, y.2 as int);
            x.port(p.den(), t.den(), items.den()) && x.facts(pre@, ps@)
        },
{
    let x = read_window_numbers(p, items, ps)?;
    check_window_read_terms(p, &x)?;
    check_window_read_name(p, t, &x)?;
    let (n, l) = find_read_facts(&x, pre, ps, steps)?;
    check_words_facts(&x, pre, steps)?;
    check_window_facts(&x, pre, steps)?;
    proof {
        lemma_slid_form(*p, *t, items.den(), x, n as int, l as int);
        lemma_slid_facts(pre@, ps@, x, n as int, l as int);
    }
    Ok((x, n, l))
}

} // verus!
