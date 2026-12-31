//! Rule::ReachingDefs, value half: **the read of a whole group, said by position.**
//!
//! Attention that takes pictures reads, at every position of a picture, up to the picture's last
//! position (`coral-plan-units`' `GroupReadForm`): member `j` of batch token `t` is position
//! `low[t] + j`, below `high[t]`. It is the read through a window (`values_in_window`) with another
//! end, and it needs no other source: **what token `t` reads is what the read by position gives for
//! the last token of its group**, token `t + (high[t] - own)` for `own` the token's own position
//! plus one. That token is one of the same request, since `high[t] <= length[s]`; the cell and the
//! name of a position do not depend on the token that reads; and the cut between the rows of
//! earlier records and those of this step is the request's. So the point `(t, j)` stands for the
//! point `(t + high[t] - own, low[t] + j)` of the read by position, where a read through a window
//! keeps its token (`lemma_group_by_position`). The two pieces are found and checked as before.
//!
//! The read by position has a point for every position from the request's first listed page on. It
//! asks no first position of the last token. That `low[t]` lies on a listed page is a fact of the
//! port on every token (`past_first`), where the members get their points.
//!
//! Seven facts make the step: the three of a read through a window, `own <= high[t] <= length[s]`,
//! `low[t] < high[t]` for every token, and `query_start[s + 1] <= N`. The read by position speaks
//! of the tokens below `N`, and the last token of a group is another one than the token that reads:
//! only the last fact says that it is one of them. The one before gives `high[t]` a value at a
//! token of no request too, where a point of the read is asked for one.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::entry_page::*;
#[cfg(verus_keep_ghost)]
use crate::fact_spans::spans_ok;
use crate::kv_terms::*;
#[cfg(verus_keep_ghost)]
use crate::own_name::links_ready;
#[cfg(verus_keep_ghost)]
use crate::reach_reindex::stores_den;
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use crate::step_terms::*;
use crate::values_facts::*;
use crate::values_index::*;
use crate::values_pieces::*;
use crate::values_in_window::*;
use crate::values_src::*;
use crate::released_pages_terms::*;
use crate::same_step_kv_read::*;
use crate::same_step_kv_read_proof::*;
use crate::same_step_kv_read_check::*;
use crate::words_live::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::params_in;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: a read that names its members from a word of the token and ends at another, whose
/// guards, name or cells are not those of the read of a group, or whose unit lacks one of its seven
/// facts.
pub const CAUSE_GROUP_READ_FORM: &'static str =
    "a read that ends at a word of its row is not the read of a group, with its seven facts";

// ---------------------------------------------------------------- Statements
/// `high[t] - low[t] - 1 - j`: member `j` is below the end of the token's group.
#[verifier::opaque]
pub open spec fn group_end_guard(low: ReleasedPageCounts, high: ReleasedPageCounts) -> Affine {
    affine_sum(
        linear_sum(-1, seq![(-1, coordinate_var(1))]),
        seq![(1, released_count_word(high, 0)), (-1, released_count_word(low, 0))],
    )
}

/// A read of a group: that through a window with the same words, and the word at which each token's
/// group ends.
pub ghost struct GroupKvRead {
    /// The read through a window. Its guard on the token's own position is not used.
    pub window_read: WindowedKvRead,
    /// The position after the last one of the token's group.
    pub high: ReleasedPageCounts,
}

/// The read by member: the view of the read through a window, with `group_end_guard` in the place
/// of its third guard.
#[verifier::opaque]
pub open spec fn group_read_view(g: GroupKvRead) -> View {
    let v = window_read_view(g.window_read.kv, g.window_read.tables, g.window_read.window);
    View { guards: v.guards.update(2, group_end_guard(g.window_read.tables.low, g.high)), ..v }
}

/// `c >= 0` for each live token `t` and its request `s`, coordinates 0 and 1.
// verus-lint: allow(no-new-open-spec): a constant fact, compared whole
pub open spec fn token_fact(kv: SameStepKvReadSpec, conclusion: Affine) -> MemAssert {
    let guards = seq![
        affine_sum(
            linear_sum(0, seq![(1, coordinate_var(0))]),
            seq![(-1, query_start_word(kv, 0, 1))],
        ),
        affine_sum(
            linear_sum(-1, seq![(-1, coordinate_var(0))]),
            seq![(1, query_start_word(kv, 1, 1))],
        ),
    ];
    MemAssert::AllHold {
        rank: 2,
        bounds: seq![
            parameter_plus(kv.live_token_count_param, 0),
            parameter_plus(kv.live_request_count_param, 0),
        ],
        guards,
        conclusion,
    }
}

/// `high[t]` is the token's own position plus one, or more.
#[verifier::opaque]
pub open spec fn group_end_reaches_token_fact(
    kv: SameStepKvReadSpec,
    high: ReleasedPageCounts,
) -> MemAssert {
    token_fact(
        kv,
        affine_sum(
            linear_sum(-1, seq![(-1, coordinate_var(0))]),
            seq![
                (1, released_count_word(high, 0)),
                (-1, request_length_word(kv, 1)),
                (1, query_start_word(kv, 1, 1)),
            ],
        ),
    )
}

/// `high[t] <= length[s]`.
#[verifier::opaque]
pub open spec fn group_end_within_length_fact(
    kv: SameStepKvReadSpec,
    high: ReleasedPageCounts,
) -> MemAssert {
    token_fact(
        kv,
        affine_sum(
            linear_sum(0, seq![]),
            seq![(1, request_length_word(kv, 1)), (-1, released_count_word(high, 0))],
        ),
    )
}

/// `high[t] - low[t] - 1 >= 0`, for every token, one of no request too: each has a word there.
#[verifier::opaque]
pub open spec fn group_not_empty_fact(
    kv: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    high: ReleasedPageCounts,
) -> MemAssert {
    let conclusion = affine_sum(
        linear_sum(-1, seq![]),
        seq![(1, released_count_word(high, 0)), (-1, released_count_word(low, 0))],
    );
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![parameter_plus(kv.live_token_count_param, 0)],
        guards: seq![],
        conclusion,
    }
}

/// `N - query_start[s + 1] >= 0`: the tokens of each live request are among the tokens.
#[verifier::opaque]
pub open spec fn query_end_within_batch_fact(kv: SameStepKvReadSpec) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![parameter_plus(kv.live_request_count_param, 0)],
        guards: seq![],
        conclusion: affine_sum(
            parameter_plus(kv.live_token_count_param, 0),
            seq![(-1, query_start_word(kv, 1, 0))],
        ),
    }
}

impl GroupKvRead {
    /// The seven facts.
    // verus-lint: allow(no-new-open-spec): a list of seven opaque facts
    pub open spec fn facts(self) -> Seq<MemAssert> {
        let (kv, high) = (self.window_read.kv, self.high);
        self.window_read.facts() + seq![
            group_end_reaches_token_fact(kv, high),
            group_end_within_length_fact(kv, high),
            group_not_empty_fact(kv, self.window_read.tables.low, high),
            query_end_within_batch_fact(kv),
        ]
    }

    /// The read by member under the name `t`, on one side of the cut.
    // verus-lint: allow(no-new-open-spec): names one slice
    pub open spec fn by_member(self, t: TargetName, neg: bool) -> MemAssert {
        restrict(
            MemAssert::Stores { view: group_read_view(self), target: t },
            guard_or_complement(
                old_length_cut_by_member(self.window_read.kv, self.window_read.tables.low),
                neg,
            ),
        )
    }
}

/// **The read by position gives the read of a group**, on one side of the cut, at one memory where
/// the seven facts hold.
pub proof fn lemma_group_by_position(
    h: ReadContext,
    m: Mem,
    g: GroupKvRead,
    ts: (TargetName, TargetName),
    neg: bool,
)
    requires
        g.window_read.args_ok(h.args),
        window_names_match(g.window_read.tables.low, ts.0, ts.1),
        forall|i: int| 0 <= i < 7 ==> int_fact_holds(m, h.args, #[trigger] g.facts()[i]),
        holds(h.cx, m, h.args, h.names, g.window_read.by_position(ts.1, neg), h.env),
    ensures
        holds(h.cx, m, h.args, h.names, g.by_member(ts.0, neg), h.env),
{
    crate::values_in_window::group_end::lemma_group_points(h, m, g, ts, neg);
}

/// Both pieces of the read by position, with the seven facts, give the read of a group.
proof fn lemma_group_found(
    d: DeploymentData,
    at: (nat, int),
    g: GroupKvRead,
    ts: (TargetName, TargetName),
    l: NameLink,
    more: Seq<(MemAssert, IntFactSource)>,
)
    requires
        at.0 < d.plans@.len(),
        contracts_named(d, at.0 as int),
        window_names_match(g.window_read.tables.low, ts.0, ts.1),
        forall|args: Args| #[trigger]
            params_in(args, d.plans@[at.0 as int].frame.params@) ==> g.window_read.args_ok(args),
        forall|args: Args| #[trigger]
            args_ok(d.den(), at.0, args) ==> facts_quiet(d.den(), at.0, args, at.1, more),
        facts_of(more) == g.facts() && all_live(more, at.1),
        piece_found(d.den(), at.0, at.1, g.window_read.by_position(ts.1, false)),
        named_found(d.den(), at.0, at.1, g.window_read.by_position(ts.1, true), l),
    ensures
        pieces_found(
            d.den(),
            at.0,
            at.1,
            MemAssert::Stores { view: group_read_view(g), target: ts.0 },
        ),
{
    crate::values_in_window::group_end::lemma_group_pieces(d, at, g, ts, l, more);
}

// ---------------------------------------------------------------- The forms, as data
/// `group_read_view` as data.
fn group_read_view_data(
    kv: &SameStepKvReadData,
    ws: &WindowedReadTables,
    window: i64,
    high: &ReleasedPageCounts,
    x: Ghost<WindowedKvRead>,
) -> (r: ViewData)
    requires
        read_numbers_bounded(*kv),
        x@.kv == kv.den() && x@.tables == *ws && x@.window == window as int,
    ensures
        r.den() == group_read_view(GroupKvRead { window_read: x@, high: *high }),
{
    let mut r = window_read_view_data(kv, ws, window);
    let ghost v = r.den();
    let ghost old = r.guards@;
    let upto = affine_two_words_data(
        one_coordinate_data(-1, -1, 1),
        (1, first_word_data(high, 0)),
        (-1, first_word_data(&ws.low, 0)),
    );
    proof {
        reveal(ViewData::den);
        reveal(window_read_view);
        reveal(group_end_guard);
        assert(affines_den(r.guards@).len() == 6);
    }
    r.guards.remove(2);
    r.guards.insert(2, upto);
    proof {
        reveal(group_read_view);
        assert(r.guards@ =~= old.update(2, upto));
        assert(affines_den(r.guards@) =~= affines_den(old).update(
            2,
            group_end_guard(ws.low, *high),
        ));
    }
    r
}

/// `token_fact` as data.
fn token_fact_data(kv: &SameStepKvReadData, conclusion: AffineData) -> (r: AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == token_fact(kv.den(), conclusion.den()),
{
    let ghost k = conclusion.den();
    let bounds =
        vec![parameter_plus_data(kv.live_token_count_param, 0), parameter_plus_data(kv.live_request_count_param, 0)];
    let guards =
        vec![
        affine_one_word_data(one_coordinate_data(0, 1, 0), -1, query_start_word_data(kv, 0, 1)),
        affine_one_word_data(one_coordinate_data(-1, -1, 0), 1, query_start_word_data(kv, 1, 1)),
    ];
    proof {
        reveal(SameStepKvReadData::den);
        reveal(AssertData::den);
        let want = token_fact(kv.den(), k);
        assert(linears_den(bounds@) =~= want->AllHold_bounds);
        assert(affines_den(guards@) =~= want->AllHold_guards);
    }
    AssertData::AllHold { rank: 2, bounds, guards, conclusion }
}

/// `group_end_reaches_token_fact` as data.
fn group_end_reaches_token_fact_data(kv: &SameStepKvReadData, high: &ReleasedPageCounts) -> (r:
    AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == group_end_reaches_token_fact(kv.den(), *high),
{
    reveal(group_end_reaches_token_fact);
    token_fact_data(
        kv,
        affine_three_words_data(
            one_coordinate_data(-1, -1, 0),
            (1, first_word_data(high, 0)),
            (-1, request_length_word_data(kv, 1)),
            (1, query_start_word_data(kv, 1, 1)),
        ),
    )
}

/// `group_end_within_length_fact` as data.
fn group_end_within_length_fact_data(kv: &SameStepKvReadData, high: &ReleasedPageCounts) -> (r:
    AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == group_end_within_length_fact(kv.den(), *high),
{
    reveal(group_end_within_length_fact);
    token_fact_data(
        kv,
        affine_two_words_data(
            constant_data(0),
            (1, request_length_word_data(kv, 1)),
            (-1, first_word_data(high, 0)),
        ),
    )
}

/// `group_not_empty_fact` as data.
fn group_not_empty_fact_data(
    kv: &SameStepKvReadData,
    low: &ReleasedPageCounts,
    high: &ReleasedPageCounts,
) -> (r: AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == group_not_empty_fact(kv.den(), *low, *high),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(group_not_empty_fact);
    }
    build_fact_over_one_coordinate(
        parameter_plus_data(kv.live_token_count_param, 0),
        affine_two_words_data(
            constant_data(-1),
            (1, first_word_data(high, 0)),
            (-1, first_word_data(low, 0)),
        ),
    )
}

/// `query_end_within_batch_fact` as data.
fn query_end_within_batch_fact_data(kv: &SameStepKvReadData) -> (r: AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == query_end_within_batch_fact(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(query_end_within_batch_fact);
    }
    build_fact_over_one_coordinate(
        parameter_plus_data(kv.live_request_count_param, 0),
        affine_one_word_data(
            parameter_plus_data(kv.live_token_count_param, 0),
            -1,
            query_start_word_data(kv, 1, 0),
        ),
    )
}

/// The lengths' table: the first word of a fact whose second is the end of the token's group, as
/// `high[t] <= length[s]` is written. A guess; the check compares the facts whole.
fn find_length_table(pre: &Vec<AssertData>, high: &ReleasedPageCounts) -> (r: Option<
    (BufferIx, i64),
>) {
    let mut i: usize = 0;
    while i < pre.len()
        decreases pre@.len() - i,
    {
        if let AssertData::AllHold { conclusion, .. } = &pre[i] {
            let ws = &conclusion.words;
            if ws.len() == 2 && ws[0].0 == 1 && ws[1].0 == -1 && ws[1].1.buffer.0 == high.buffer
                && ws[1].1.index.constant == high.at {
                return Some((ws[0].1.buffer, ws[0].1.index.constant));
            }
        }
        i += 1;
    }
    None
}

/// Whether the read ends at a word of its token, not at the token's own position: its third guard
/// loads two words.
pub fn ends_at_group(v: &ViewData) -> (r: bool) {
    v.guards.len() == 6 && v.guards[2].words.len() == 2
}

// ---------------------------------------------------------------- The check
fn group_refused(q: usize, at: (Option<usize>, usize)) -> (r: Refusal) {
    refuse_piece(q, at, CAUSE_GROUP_READ_FORM, vec![])
}

/// **A read of a group, in the two pieces of the read by position**: the rows of earlier records,
/// and the rows this step wrote, those after the reader too. `g` cuts the read by position where
/// the first token of this step is.
#[allow(clippy::useless_vec, reason = "Verus specifies the vec macro, and the proof reads its list")]
pub fn check_group_pieces(
    d: &DeploymentData,
    rd: &ReadAt,
    read: (&ViewData, &TargetData),
    g: &AffineData,
    pieces: (&PieceData, &PieceData),
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r is Ok ==> pieces_found(
            d.den(),
            rd.q as nat,
            rd.c as int,
            MemAssert::Stores { view: read.0.den(), target: read.1.den() },
        ),
{
    let ((v, t), q, c, at) = (read, rd.q, rd.c, rd.at);
    if c >= d.plans[q].units.len() {
        return Err(group_refused(q, at));
    }
    let (k, un) = (contract_at(d, q, c), &d.plans[q].units[c]);
    if k.events.is_empty() || un.int_srcs.is_empty() || v.guards.len() != 6
        || v.guards[2].words.len() != 2 {
        return Err(group_refused(q, at));
    }
    let pre = &k.events[0].int_pre;
    let end = &v.guards[2].words[0].1;
    let high = ReleasedPageCounts { buffer: end.buffer.0, at: end.index.constant, kind: end.kind };
    let lens = match find_length_table(pre, &high) {
        Some(y) => y,
        None => return Err(group_refused(q, at)),
    };
    let (kv, ws, window, b) = match read_data_of_window_with_lengths(v, t, pre, lens) {
        Some(y) => y,
        None => return Err(group_refused(q, at)),
    };
    let ghost sc = WindowedKvRead {
        kv: kv.den(),
        tables: ws,
        window: window as int,
        request_capacity: b as int,
    };
    let (vx, tx) = (port_read_view_data(&kv), build_position_target(t));
    if !(view_eq(v, &group_read_view_data(&kv, &ws, window, &high, Ghost(sc)))
        && check_window_names(&ws.low, t, &tx) && affine_eq(g, &old_length_cut_data(&kv))
        && check_window_args(&kv, b, &d.plans[q].frame.params)) {
        return Err(group_refused(q, at));
    }
    let wants =
        vec![
        window_start_fact_data(&kv, &ws.low),
        request_length_fact_data(&kv, b),
        listed_positions_fact_data(&kv, &ws.listed),
        group_end_reaches_token_fact_data(&kv, &high),
        group_end_within_length_fact_data(&kv, &high),
        group_not_empty_fact_data(&kv, &ws.low, &high),
        query_end_within_batch_fact_data(&kv),
    ];
    let srcs = &un.int_srcs[0].srcs;
    let mut facts: Vec<SrcData> = Vec::new();
    let mut i: usize = 0;
    while i < wants.len()
        invariant
            i <= wants@.len(),
        decreases wants@.len() - i,
    {
        match find_fact_source(pre, srcs, &wants[i]) {
            Some(f) => facts.push(f),
            None => return Err(refuse_piece(q, at, CAUSE_GROUP_READ_FORM, vec![i as i64])),
        }
        i += 1;
    }
    let (more, said, _) = check_facts(d, q, c, &facts, rd.spans, (at.0, at.1, 0), steps)?;
    if said.len() != 7 || wants.len() != 7 {
        return Err(group_refused(q, at));
    }
    let mut j: usize = 0;
    while j < 7
        invariant
            j <= 7 && said@.len() == 7 && wants@.len() == 7,
            forall|i: int| 0 <= i < j ==> (#[trigger] said@[i]).den() == wants@[i].den(),
        decreases 7 - j,
    {
        if !check_same_fact(&said[j], &wants[j]) {
            return Err(group_refused(q, at));
        }
        j += 1;
    }
    let n = match neg1_x(g) {
        Some(n) => n,
        None => return Err(group_refused(q, at)),
    };
    let l = check_named_piece(d, rd, (&vx, &tx), &n, pieces.1, wix, steps)?;
    let old = slice_view(&vx, Some(g));
    check_piece(d, rd, (&old, &tx), pieces.0, 0, wix, steps)?;
    proof {
        let gc = GroupKvRead { window_read: sc, high };
        assert(facts_of(more@) =~= gc.facts()) by {
            let (fs, w) = (facts_of(more@), gc.facts());
            assert(fs.len() == 7 && w.len() == 7);
            assert(forall|j: int| 0 <= j < 7 ==> #[trigger] fs[j] == said@[j].den());
            assert(fs[0] == w[0] && fs[1] == w[1] && fs[2] == w[2] && fs[3] == w[3] && fs[4] == w[4]
                && fs[5] == w[5] && fs[6] == w[6]);
            assert forall|j: int| 0 <= j < 7 implies #[trigger] fs[j] == w[j] by {
                assert(j == 0 || j == 1 || j == 2 || j == 3 || j == 4 || j == 5 || j == 6);
            }
        }
        lemma_restrict(vx, tx, *g, old);
        reveal(stores_den);
        lemma_group_found(*d, (q as nat, c as int), gc, (t.den(), tx.den()), l@, more@);
    }
    Ok(())
}

} // verus!
