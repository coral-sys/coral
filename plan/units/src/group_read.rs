//! The attention read of a whole group of positions (`Pick::Group`): a token whose step is in a
//! group, such as a place of a picture, reads every position of the group, those after it too.
//!
//! It is the read through a window (`window_read`) with another end. `low[t]` is the first position
//! that batch token `t` reads, as there. The last one is not the token's own but the last of its
//! group: `high[t]` is that position plus one. So member `j` of token `t` is position `low[t] + j`,
//! and the token has `high[t] - low[t]` members. The split over pages, the listed places, the name
//! and the cells are those of the read through a window, word for word, and so are the facts on
//! `first`, `low` and `listed`. The facts on the token's own position are replaced by these, where
//! `own` is the token's own position in request `s` plus one:
//!
//! 1. `high[t] >= own` and `high[t] <= len[s]`: the token reads itself, and nothing past what its
//!    request has with this step;
//! 2. `high[t] - low[t] <= window`: the most members a token has, the graph's window and the widest
//!    group less one;
//! 3. `high[t] - low[t] >= 1`: a token reads one position at least. Without it a first position
//!    after the group's end would give a count below 0.
//!
//! A token whose first position is not 0 need not have `window` members: an early place of a group
//! has fewer. So the count says nothing of the token's own position, and the name of the last
//! member says nothing of which token reads: `coral-plan-dataflow`' `place_name` does.
//!
//! That `high[t]` is the end of the token's group is no fact of the plan. The run's rule asks it of
//! each record (`execution::kernel_contract::members_exact`): the members are the steps of the
//! graph's window, in order.
//!
//! A request that is read whole has the same form, with tables `low` and `first` that hold 0.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::key_forms::from_token_word;
use crate::paged_read::*;
use crate::read_check::*;
use crate::read_points::*;
use crate::window_read_check::*;
use crate::window_read::*;
use crate::unit_port::*;
use crate::unit_sound::*;
use crate::words::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_plan_analysis::ranges::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Why a read of a group is refused, beside the causes of a read through a window: each a fixed
/// phrase, asserted by its test.
pub const GROUP_END_GUARD: &'static str =
    "a read of a group does not go from the token's first position up to the end of its group";

/// See `GROUP_END_GUARD`.
pub const GROUP_COUNT: &'static str =
    "a read of a group does not count its members from the token's first position to the end of its group";

/// See `GROUP_END_GUARD`.
pub const GROUP_LENGTHS: &'static str =
    "no fact ties the end of a token's group to its request's length";

/// See `GROUP_END_GUARD`.
pub const GROUP_OWN: &'static str =
    "no fact says that a token's group ends behind the token's own position";

/// See `GROUP_END_GUARD`.
pub const GROUP_WITHIN: &'static str =
    "no fact says that a token's group ends within its request's length";

/// See `GROUP_END_GUARD`.
pub const GROUP_MOST: &'static str =
    "no fact says that no token reads more positions than the read has members";

/// See `GROUP_END_GUARD`.
pub const GROUP_LEAST: &'static str = "no fact says that every token reads one position at least";

// ---------------------------------------------------------------- Statements
/// What the check reads off a read of a group: the tables and numbers of a read through a window,
/// and where each token's group ends.
pub ghost struct GroupReadForm {
    /// The read through a window with the same tables. Of its terms those on the token's own
    /// position are not used.
    pub x: WindowReadForm,
    /// The position after the last one of the token's group, a word a token.
    pub high: TableAt,
}

impl GroupReadForm {
    /// `high[t] - low[t]`, as words.
    // verus-lint: allow(no-new-open-spec): a constant list of two words, compared whole
    pub open spec fn span_words(self) -> Seq<(int, Word)> {
        seq![(1int, table(self.high, 0, 0)), (-1int, table(self.x.low, 0, 0))]
    }

    /// `high[t] - low[t]`: how many positions the token reads.
    // verus-lint: allow(no-new-open-spec): names one term
    pub open spec fn count(self) -> Affine {
        Affine { linear: lin_c(0), words: self.span_words() }
    }

    /// `high[t] - low[t] - 1 - j`: member `j` is at most the last position of the token's group.
    // verus-lint: allow(no-new-open-spec): names one term
    pub open spec fn upto(self) -> Affine {
        Affine { linear: dims_lin(-1, seq![(-1, 1)]), words: self.span_words() }
    }

    /// The box and the guards: those of the read through a window, but for the end.
    #[verifier::opaque]
    pub open spec fn shape(self, v: View, items: Affine) -> bool {
        let (y, f) = (self.x, self.x.f);
        &&& f.ends is None && items == (Affine {
            linear: scaled_param(1, f.token_count_param),
            words: Seq::empty(),
        })
        &&& v.rank == 6
        &&& v.bounds == seq![
            items.linear,
            lin_c(y.window),
            lin_c(f.e),
            scaled_param(1, f.r.s),
            lin_c(f.c),
            lin_c(f.r.pp),
        ]
        &&& v.guards == seq![
            f.r.request_holds_token()[0],
            f.r.request_holds_token()[1],
            self.upto(),
            y.splits()[0],
            y.splits()[1],
            y.on_list(),
        ]
    }

    /// `p` is the read of a group for the live tokens `items`, and `t` names its members by request
    /// and position.
    #[verifier::opaque]
    pub open spec fn port(self, p: Port, t: TargetName, items: Affine) -> bool {
        &&& self.shape(p.view, items) && self.x.window >= 1 && self.x.f.r.pp >= 1
        &&& p.members == self.count() && p.pin == pinned(self.x.f.pin())
        &&& t.pin == p.pin && t.index == self.x.position() && t.group.words.len() == 0
            && t.element.words.len() == 0
    }

    /// `high[t]` less the token's own position plus one.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn past_own(self) -> Affine {
        let words = seq![
            (1int, table(self.high, 0, 0)),
            (-1int, table(self.x.f.lens, 0, 1)),
            (1int, table(self.x.f.r.b, 1, 1)),
        ];
        Affine { linear: dims_lin(-1, seq![(-1, 0)]), words }
    }

    /// `len[s] - high[t]`.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn within(self) -> Affine {
        Affine {
            linear: lin_c(0),
            words: seq![(1int, table(self.x.f.lens, 0, 1)), (-1int, table(self.high, 0, 0))],
        }
    }

    /// `window` less the token's count, for every live token.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn at_most(self) -> MemAssert {
        let conclusion = Affine {
            linear: lin_c(self.x.window),
            words: seq![(-1int, table(self.high, 0, 0)), (1int, table(self.x.low, 0, 0))],
        };
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![scaled_param(1, self.x.f.token_count_param)],
            guards: Seq::empty(),
            conclusion,
        }
    }

    /// The token's count less 1, for every live token.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn at_least(self) -> MemAssert {
        let conclusion = Affine { linear: lin_c(-1), words: self.span_words() };
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![scaled_param(1, self.x.f.token_count_param)],
            guards: Seq::empty(),
            conclusion,
        }
    }

    /// The facts on the query starts and the lengths, those on `first`, `low` and `listed`, and the
    /// four on `high`, are among `pre`.
    #[verifier::opaque]
    pub open spec fn facts(self, pre: Seq<AssertData>, ps: Seq<Ivl>) -> bool {
        let y = self.x;
        &&& y.f.facts(pre, ps)
        &&& has_fact(pre, y.first_low()) && has_fact(pre, y.low_low()) && has_fact(pre, y.fits())
            && has_fact(pre, y.lists_all())
        &&& has_fact(pre, y.f.for_tokens(Seq::empty(), y.past_first())) && has_fact(
            pre,
            y.f.for_tokens(Seq::empty(), self.past_own()),
        )
        &&& has_fact(pre, y.f.for_tokens(Seq::empty(), self.within())) && has_fact(
            pre,
            self.at_most(),
        ) && has_fact(pre, self.at_least())
    }
}

// ---------------------------------------------------------------- The check
/// The tables and numbers of a read of a group.
#[derive(Clone, Copy)]
pub struct GroupReadData {
    /// Those of the read through a window.
    pub x: WindowReadData,
    /// The position after the last one of each token's group.
    pub high: TableAt,
}

impl GroupReadData {
    /// The form, for facts on the query starts and the lengths that cover `n` requests and lengths
    /// up to `l`.
    // verus-lint: allow(no-new-open-spec): the ghost form of these numbers
    pub open spec fn form(self, n: int, l: int) -> GroupReadForm {
        GroupReadForm { x: self.x.form(n, l), high: self.high }
    }

    /// `high[t] - low[t]`, plus a linear part.
    fn span_data(self, linear: LinearData) -> (r: AffineData)
        ensures
            r.den() == (Affine { linear: linear.den(), words: self.form(0, 0).span_words() }),
    {
        let r = AffineData {
            linear,
            words: vec![(1, table_data(self.high, 0, 0)), (-1, table_data(self.x.low, 0, 0))],
        };
        assert(r.den().words =~= self.form(0, 0).span_words());
        r
    }
}

/// Whether the word's index is its table's place and coordinate `d` of a point, nothing more.
fn by_coordinate(w: &WordData, d: u64) -> bool {
    let ts = &w.index.terms;
    w.index.stride_terms.is_empty() && ts.len() == 1 && ts[0].0 == 1
        && matches!(ts[0].1, VarData::Dim(x) if x == d)
}

/// The lengths' table: the first word of a fact whose second is the end of a token's group, as
/// `high[t] <= len[s]` is written for the requests whose first tokens the table `starts` has. The
/// port does not load it, so the facts have to say which it is. A guess: whoever asks compares the
/// facts whole.
///
/// All tables may stand in one buffer, so what tells the lengths is their index, the request. A
/// fact that a row's group ends no later than the next row's names both words by the row, and is
/// passed over wherever it stands. A unit that reads two stores has a right fact for each, with the
/// same `high`: the port's own is the one behind the port's `starts`.
pub fn lengths_of(pre: &Vec<AssertData>, (high, starts): (TableAt, TableAt), steps: &mut u64) -> (r:
    Option<TableAt>) {
    let mut i: usize = 0;
    while i < pre.len()
        decreases pre@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if let AssertData::AllHold { guards, conclusion, .. } = &pre[i] {
            let ws = &conclusion.words;
            if !guards.is_empty() && guards[0].words.len() == 1 && ws.len() == 2 && ws[0].0 == 1
                && ws[1].0 == -1 && by_coordinate(&ws[0].1, 1) && by_coordinate(&ws[1].1, 0) {
                let (a, b) = (table_of(&ws[0]), table_of(&ws[1]));
                let of = table_of(&guards[0].words[0]);
                let own = of.buf == starts.buf && of.at == starts.at;
                if own && b.buf == high.buf && b.at == high.at {
                    return Some(a);
                }
            }
        }
        i += 1;
    }
    None
}

/// The numbers and tables that the port and its facts name; nothing of its form but the box, the
/// pin's guards and the sizes.
fn read_group_numbers(
    p: &PortData,
    items: &AffineData,
    pre: &Vec<AssertData>,
    ps: &Vec<Ivl>,
    steps: &mut u64,
) -> (r: Result<GroupReadData, &'static str>)
    ensures
        r matches Ok(g) ==> {
            &&& g.x.sized() && g.x.s < ps@.len() && g.x.token_count_param < ps@.len()
                && ps@[g.x.s as int].0 >= 0
            &&& p.view.bounds@.len() == 6 && p.view.guards@.len() == 6 && box_ok(
                g.x,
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
    if v.guards[2].words.len() != 2 {
        return Err(GROUP_END_GUARD);
    }
    if v.guards[3].words.len() != 2 {
        return Err(WINDOW_READ_SPLIT);
    }
    let (high, low, first) = (
        table_of(&v.guards[2].words[0]),
        table_of(&v.guards[2].words[1]),
        table_of(&v.guards[3].words[1]),
    );
    let listed = table_of(&v.guards[5].words[0]);
    let lens = match lengths_of(pre, (high, b), steps) {
        Some(t) => t,
        None => return Err(GROUP_LENGTHS),
    };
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
    Ok(GroupReadData { x, high })
}

/// The other four guards, and the count.
#[verifier::opaque]
spec fn group_terms_ok(g: GroupReadData, p: PortData) -> bool {
    let (gs, f) = (p.view.guards@, g.form(0, 0));
    &&& gs[2].den() == f.upto() && gs[3].den() == f.x.splits()[0] && gs[4].den() == f.x.splits()[1]
        && gs[5].den() == f.x.on_list()
    &&& p.members.den() == f.count()
}

/// The four guards of a token's positions and pages, and its count.
fn check_group_terms(p: &PortData, g: &GroupReadData) -> (r: Result<(), &'static str>)
    requires
        g.x.sized(),
        p.view.guards@.len() == 6,
    ensures
        r is Ok ==> group_terms_ok(*g, *p),
{
    let x = &g.x;
    if !affine_eq(&p.view.guards[2], &g.span_data(one_dim(-1, -1, 1))) {
        return Err(GROUP_END_GUARD);
    }
    if !affine_eq(&p.members, &g.span_data(const_data(0))) {
        return Err(GROUP_COUNT);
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
        reveal(group_terms_ok);
    }
    Ok(())
}

/// The four facts on the end of a token's group, and that no token reads a page that has left.
#[verifier::opaque]
spec fn high_facts(g: GroupReadData, pre: Seq<AssertData>) -> bool {
    let (y, f) = (g.form(0, 0), g.x.form(0, 0));
    &&& has_fact(pre, f.f.for_tokens(Seq::empty(), f.past_first())) && has_fact(
        pre,
        f.f.for_tokens(Seq::empty(), y.past_own()),
    )
    &&& has_fact(pre, f.f.for_tokens(Seq::empty(), y.within())) && has_fact(pre, y.at_most())
        && has_fact(pre, y.at_least())
}

/// See `high_facts`.
fn check_high_facts(g: &GroupReadData, pre: &Vec<AssertData>, steps: &mut u64) -> (r: Result<
    (),
    &'static str,
>)
    requires
        g.x.sized(),
    ensures
        r is Ok ==> high_facts(*g, pre@),
{
    let x = &g.x;
    let at = (x.b, x.token_count_param, x.s);
    let ghost f = x.form(0, 0).f;
    let there = tokens_fact_in(at, pre, None, x.past_data(const_data(0), 1, 1), steps);
    if !there {
        return Err(WINDOW_READ_LEFT);
    }
    let own = AffineData {
        linear: one_dim(-1, -1, 0),
        words:
            vec![(1, table_data(g.high, 0, 0)), (-1, table_data(x.lens, 0, 1)), (1, table_data(x.b, 1, 1))],
    };
    assert(own.den().words =~= g.form(0, 0).past_own().words);
    let own_there = tokens_fact_in(at, pre, None, own, steps);
    if !own_there {
        return Err(GROUP_OWN);
    }
    let within = AffineData {
        linear: const_data(0),
        words: vec![(1, table_data(x.lens, 0, 1)), (-1, table_data(g.high, 0, 0))],
    };
    assert(within.den().words =~= g.form(0, 0).within().words);
    let within_there = tokens_fact_in(at, pre, None, within, steps);
    if !within_there {
        return Err(GROUP_WITHIN);
    }
    let most = AffineData {
        linear: const_data(x.window),
        words: vec![(-1, table_data(g.high, 0, 0)), (1, table_data(x.low, 0, 0))],
    };
    let (of_token, a_token) = (
        vec![param_data(1, x.token_count_param)],
        vec![param_data(1, x.token_count_param)],
    );
    let (none, no_guard): (Vec<AffineData>, Vec<AffineData>) = (Vec::new(), Vec::new());
    proof {
        assert(linears_den(of_token@) =~= seq![scaled_param(1, x.token_count_param)] && affines_den(
            none@,
        ) =~= Seq::empty());
        assert(linears_den(a_token@) =~= seq![scaled_param(1, x.token_count_param)] && affines_den(
            no_guard@,
        ) =~= Seq::empty());
        assert(most.den().words =~= seq![(-1int, table(g.high, 0, 0)), (1int, table(x.low, 0, 0))]);
    }
    let most_there = fact_in(pre, of_token, none, most, steps);
    if !most_there {
        return Err(GROUP_MOST);
    }
    let least_there = fact_in(pre, a_token, no_guard, g.span_data(const_data(-1)), steps);
    if !least_there {
        return Err(GROUP_LEAST);
    }
    proof {
        assert(f.for_tokens(Seq::empty(), x.form(0, 0).past_first()) == f.for_tokens(
            one_or_none(None),
            x.form(0, 0).past_first(),
        ));
        reveal(high_facts);
    }
    Ok(())
}

/// The port and its name have the form, from what the check found in the data. The form says
/// nothing of the facts' numbers.
proof fn lemma_group_form(
    p: PortData,
    t: TargetData,
    items: Affine,
    g: GroupReadData,
    n: int,
    l: int,
)
    requires
        g.x.sized(),
        box_ok(g.x, p.view, items) && group_terms_ok(g, p) && name_ok(g.x, p, t),
    ensures
        g.form(n, l).port(p.den(), t.den(), items),
{
    reveal(box_ok);
    reveal(group_terms_ok);
    reveal(name_ok);
    let (y, f, v) = (g.form(n, l), g.x.form(n, l), p.view);
    lemma_form_numbers(g.x, n, l);
    assert(y.upto() == g.form(0, 0).upto() && y.count() == g.form(0, 0).count());
    assert(y.shape(v.den(), items)) by {
        reveal(ViewData::den);
        assert(v.den().guards =~= seq![
            f.f.r.request_holds_token()[0],
            f.f.r.request_holds_token()[1],
            y.upto(),
            f.splits()[0],
            f.splits()[1],
            f.on_list(),
        ]);
        reveal(GroupReadForm::shape);
    }
    assert(linears_den(v.bounds@)[3] == v.bounds@[3].den());
    assert(f.f.pin().guards =~= seq![v.guards@[0].den(), v.guards@[1].den()]);
    reveal(GroupReadForm::port);
}

/// The facts of the form, from those of its halves.
proof fn lemma_group_facts(pre: Seq<AssertData>, ps: Seq<Ivl>, g: GroupReadData, n: int, l: int)
    requires
        g.x.form(n, l).f.facts(pre, ps),
        words_facts(g.x, pre) && high_facts(g, pre),
    ensures
        g.form(n, l).facts(pre, ps),
{
    reveal(words_facts);
    reveal(high_facts);
    let (f, y) = (g.x.form(0, 0), g.x.form(n, l));
    assert(y.first_low() == f.first_low() && y.low_low() == f.low_low() && y.fits() == f.fits()
        && y.lists_all() == f.lists_all());
    assert(y.f.own_token() == f.f.own_token() && y.past_first() == f.past_first());
    assert(g.form(n, l).past_own() == g.form(0, 0).past_own() && g.form(n, l).within() == g.form(
        0,
        0,
    ).within() && g.form(n, l).at_most() == g.form(0, 0).at_most());
    assert(g.form(n, l).at_least() == g.form(0, 0).at_least());
    reveal(GroupReadForm::facts);
}

/// **The check of a read of a group**, sound: port `p` with its name is the read of the tokens
/// `items`, with its facts among `pre`. It gives the read, how many requests the facts cover, and
/// the longest length.
pub fn find_group(
    p: &PortData,
    t: &TargetData,
    items: &AffineData,
    pre: &Vec<AssertData>,
    ps: &Vec<Ivl>,
    steps: &mut u64,
) -> (r: Result<(GroupReadData, i64, i64), &'static str>)
    ensures
        r matches Ok(y) ==> {
            let g = y.0.form(y.1 as int, y.2 as int);
            g.port(p.den(), t.den(), items.den()) && g.facts(pre@, ps@)
        },
{
    let g = read_group_numbers(p, items, pre, ps, steps)?;
    check_group_terms(p, &g)?;
    check_window_read_name(p, t, &g.x)?;
    let (n, l) = find_read_facts(&g.x, pre, ps, steps)?;
    check_words_facts(&g.x, pre, steps)?;
    check_high_facts(&g, pre, steps)?;
    proof {
        lemma_group_form(*p, *t, items.den(), g, n as int, l as int);
        lemma_group_facts(pre@, ps@, g, n as int, l as int);
    }
    Ok((g, n, l))
}

/// Some fact of `pre` is `c >= 0` for each live token, parameter `at.1`, and its request, parameter
/// `at.2`, of the query starts `at.0`: what the crate of the values asks of the two words that name
/// a token's query.
pub fn token_fact_there(
    at: (TableAt, u64, u64),
    pre: &Vec<AssertData>,
    c: AffineData,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> forall|f: ReadForm|
            f.r.b == at.0 && f.token_count_param == at.1 && f.r.s == at.2 ==> has_fact(
                pre@,
                #[trigger] f.for_tokens(Seq::empty(), c.den()),
            ),
{
    if at.0.at == i64::MAX {
        return false;
    }
    tokens_fact_in(at, pre, None, c, steps)
}

} // verus!
