//! **A paged read stays with the places of its own request.** A member of a token stands for a
//! place: its own, or the last place of its block (`member_place`). Wherever the unit's entry facts
//! hold, each point of the read's view is of the one request that owns the token; the place of its
//! member is below the request's length; and the view's page is the page of that place. So of a
//! request's row in the page table the read takes only the pages that its length reaches, whatever
//! stands after them (`lemma_own_pages`).
//!
//! The facts are part of the statement. A count of closed blocks that is too large breaks the
//! second of the three facts on it (`ReadForm::whole_blocks`), and one block more can be on a page
//! after the request's last (the test below). What an entry then names may be another request's
//! page: the table keeps old words there.
//!
//! That a request lists a page for each place below its length is not said here. The session has it
//! for every store, by places: `RequestSlotPages::has_room` and `pages_there`
//! (`coral-runtime-table-checks`).
//!
//! **A read of the blocks from before the record** (`older_form`) says so by its own guards: a
//! member is there where its block ends before the request's old length, which the read works out
//! from the tables of lengths and starts. So it needs no fact and no count, and the same is said of
//! it (`lemma_older_pages`).
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
use crate::paged_read::*;
use crate::read_at_token::*;
use crate::read_points::*;
#[cfg(verus_keep_ghost)]
use crate::request_tokens::lemma_one_owner;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{closing_place, lemma_closed_below, lemma_place_page};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::lemma_const_at;
use coral_plan_ir::data::ViewData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_ir::facts::check_is_constant_linear;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Places a member: 1, or a block's.
// verus-lint: allow(no-new-open-spec): one field, or 1
pub open spec fn member_places(f: ReadForm) -> int {
    match f.ends {
        None => 1,
        Some(w) => w.block as int,
    }
}

/// The place that member `j` stands for: its own, or the last one of its block.
// verus-lint: allow(no-new-open-spec): names one sum
pub open spec fn member_place(f: ReadForm, j: int) -> int {
    closing_place(member_places(f), j)
}

/// Places a page.
// verus-lint: allow(no-new-open-spec): one product
pub open spec fn page_places(f: ReadForm) -> int {
    member_places(f) * f.r.pp
}

/// Point `pt` is of request `pt[3]`, whose token it is and whose length is above the place of the
/// member, which is the token's own or one before it; and page `pt[4]` is the page of that place,
/// one of those that the length reaches.
// verus-lint: allow(no-new-open-spec): the statement, which callers read
pub open spec fn in_own_pages(m: Mem, args: Args, f: ReadForm, pt: Point) -> bool {
    let place = member_place(f, pt[1]);
    &&& f.request_of(m, args, pt[0], pt[3])
    &&& entry(m, args, f.lens, pt[3]) matches Some(len) && 0 <= place < len && place < f.own(
        m,
        args,
        pt[0],
        pt[3],
    )
    &&& 0 < page_places(f) && 0 <= pt[4] && page_places(f) * pt[4] <= place && pt[4] == place
        / page_places(f) && pt[5] == pt[1] % f.r.pp
}

/// A point's request holds its token, and its page is its member's among the cached positions of a
/// page.
proof fn lemma_read_member(m: Mem, args: Args, f: ReadForm, v: View, pt: Point)
    requires
        f.r.shape(v) && f.r.pp > 0,
        args.ints.contains_key(ParamId(f.r.s as nat)),
        point_ok(m, args, v, pt),
    ensures
        pt.len() == 6 && f.request_of(m, args, pt[0], pt[3]) && pt[4] == pt[1] / f.r.pp && pt[5]
            == pt[1] % f.r.pp,
{
    lemma_box_at(args, f.r, v, pt);
    lemma_holds_token(m, args, f.r, v, pt);
    lemma_digits_at(m, args, f.r, v, pt);
}

/// **Where what is known of a point's token holds, the point is in its own request's pages.** The
/// facts about the count of closed blocks are asked at that one token (`ReadForm::held_at`): a
/// GPU's unit has them for its own tokens alone. Where the unit's entry facts hold of all tokens
/// they hold at each (`read_at_token::lemma_held_here`).
pub proof fn lemma_own_pages(m: Mem, args: Args, f: ReadForm, p: Port, items: Affine, pt: Point)
    requires
        f.port(p, items),
        f.held_at(m, args, pt[0]),
        point_ok(m, args, p.view, pt),
    ensures
        pt.len() == 6 && in_own_pages(m, args, f, pt),
        forall|s: int| #[trigger] f.request_of(m, args, pt[0], s) ==> s == pt[3],
{
    let (k, t, j, s) = (member_places(f), pt[0], pt[1], pt[3]);
    lemma_port_parts(f, p, items);
    lemma_known_here(m, args, f, t);
    lemma_point_token(m, args, f, p, items, pt);
    lemma_read_member(m, args, f, p.view, pt);
    let x = lemma_count_here(m, args, f, t);
    lemma_one_owner(m, args, f.whose(), t, x, s);
    lemma_length(m, args, f.by_positions(), s);
    assert forall|y: int| #[trigger] f.request_of(m, args, t, y) implies y == s by {
        lemma_one_owner(m, args, f.whose(), t, y, s);
    }
    // The member is a closed one, so its place is at most the token's own.
    let own = f.own(m, args, t, s);
    if f.ends is None {
        assert(own / 1 == own);
    }
    lemma_closed_below(k, own, j);
    vstd::arithmetic::mul::lemma_mul_nonnegative(k, j);
    // Its page among packed positions is the page of its place.
    lemma_place_page(k, f.r.pp, j);
    lemma_fundamental_div_mod(closing_place(k, j), k * f.r.pp);
    lemma_mod_bound(closing_place(k, j), k * f.r.pp);
    lemma_div_pos_is_pos(j, f.r.pp);
}

// ---------------------------------------------------------------- Older blocks alone
/// `len[s] - T[s+1] + T[s] - k - k * j`: block `j` ends before the positions that request `s` had
/// before the record.
// verus-lint: allow(no-new-open-spec): a constant term, compared whole
pub open spec fn older_guard(f: ReadForm) -> Affine {
    let k = member_places(f);
    Affine {
        linear: dims_lin(-k, seq![(-k, 1)]),
        words: length_less_token_end(f.lens, f.r.b).push((1int, table(f.r.b, 0, 3))),
    }
}

/// **The view `v` has the blocks of `f` that each token's request had closed before the record.**
/// Its guards say whose token it is, that the block ends before the old length, and which page and
/// cached position of it hold the block. Of `f` it reads the tables, the parameter of the request
/// count and the sizes, and not the count of closed blocks.
// verus-lint: allow(no-new-open-spec): the form, which the session's proof matches on
pub open spec fn older_form(f: ReadForm, v: View) -> bool {
    &&& f.r.shape(v) && f.r.pp > 0 && member_places(f) >= 1
    &&& v.guards[2] == older_guard(f) && v.bounds[2] == lin_c(f.e)
}

/// `older_form` over some tables, for blocks of `block` positions and requests counted by
/// parameter `s`.
#[verifier::opaque]
pub open spec fn shows_older_blocks(v: View, block: int, s: u64) -> bool {
    exists|f: ReadForm| #[trigger] older_form(f, v) && member_places(f) == block && f.r.s == s
}

/// What the third guard says at a point: the member's place is below the old length, by the
/// tables' words.
proof fn lemma_older_guard(m: Mem, args: Args, f: ReadForm, v: View, pt: Point)
    requires
        older_form(f, v) && point_ok(m, args, v, pt) && pt.len() == 6,
        entry(m, args, f.r.b, pt[3]) is Some && entry(m, args, f.r.b, pt[3] + 1) is Some,
    ensures
        entry(m, args, f.lens, pt[3]) matches Some(len) && member_place(f, pt[1]) < len - entry(
            m,
            args,
            f.r.b,
            pt[3] + 1,
        )->Some_0 + entry(m, args, f.r.b, pt[3])->Some_0,
{
    hide(eval_affine);
    hide(word_value);
    let (k, b) = (member_places(f), f.r.b);
    let g = older_guard(f);
    let w = (table(f.lens, 0, 3), table(b, 1, 3), table(b, 0, 3));
    assert(v.guards.len() == 5) by {
        reveal(TokenStarts::shape);
    }
    lemma_guard_at(m, args, pt, v.guards, 2);
    assert(g.words =~= seq![(1int, w.0), (-1int, w.1), (1int, w.2)]);
    lemma_dims_one(args, pt, -k, -k, 1);
    lemma_three_words(m, args, pt, g.linear, (1, -1, 1), w);
    lemma_table_at(m, args, pt, f.lens, 0, 3);
    lemma_table_at(m, args, pt, b, 1, 3);
    lemma_table_at(m, args, pt, b, 0, 3);
    vstd::arithmetic::mul::lemma_mul_unary_negation(k, pt[1]);
}

/// A point has a bound on its request, so the parameter of the request count is there.
proof fn lemma_requests_there(args: Args, r: TokenStarts, v: View, pt: Point)
    requires
        r.shape(v) && in_box(args, pt, v.rank, v.bounds),
    ensures
        args.ints.contains_key(ParamId(r.s as nat)),
{
    reveal(TokenStarts::shape);
    reveal(in_box);
    reveal_with_fuel(sum_terms, 2);
    let x = Var::Param(ParamId(r.s as nat));
    assert(eval_linear(args, pt, v.bounds[3]) is Some);
    assert(seq![(1int, x)][0] == (1int, x));
    assert(var_val(args, pt, x) is Some);
}

/// **Every point of a read of older blocks is in its own request's pages, at a place from before
/// the record**, whatever the unit's facts and counts say.
pub proof fn lemma_older_pages(m: Mem, args: Args, f: ReadForm, v: View, pt: Point)
    requires
        older_form(f, v) && point_ok(m, args, v, pt),
    ensures
        pt.len() == 6 && in_own_pages(m, args, f, pt),
        0 <= pt[1] && 0 <= pt[2] < f.e && 0 <= pt[5] < f.r.pp,
        member_place(f, pt[1]) < entry(m, args, f.lens, pt[3])->Some_0 - entry(
            m,
            args,
            f.r.b,
            pt[3] + 1,
        )->Some_0 + entry(m, args, f.r.b, pt[3])->Some_0,
{
    let (k, j) = (member_places(f), pt[1]);
    lemma_requests_there(args, f.r, v, pt);
    lemma_read_member(m, args, f, v, pt);
    lemma_older_guard(m, args, f, v, pt);
    lemma_box_at(args, f.r, v, pt);
    assert(0 <= j && 0 <= pt[2] < f.e) by {
        reveal(TokenStarts::shape);
        lemma_const_at(args, pt, f.e);
        reveal(in_box);
        assert(eval_linear(args, pt, v.bounds[1]) is Some);
        assert(eval_linear(args, pt, v.bounds[2]) == Some(f.e));
    }
    vstd::arithmetic::mul::lemma_mul_nonnegative(k, j);
    // Its page among packed positions is the page of its place.
    lemma_place_page(k, f.r.pp, j);
    lemma_fundamental_div_mod(closing_place(k, j), k * f.r.pp);
    lemma_mod_bound(closing_place(k, j), k * f.r.pp);
    lemma_div_pos_is_pos(j, f.r.pp);
}

/// `shows_older_blocks`, soundly: it is asked once a port when a session opens.
pub fn check_older_blocks(v: &ViewData, block: u64, s: u64) -> (ok: bool)
    ensures
        ok ==> shows_older_blocks(v.den(), block as int, s),
{
    let Some((requests, pp)) = read_box_bounds(v) else {
        return false;
    };
    if requests != s || block < 1 || block > i64::MAX as u64 || v.guards.len() != 5 {
        return false;
    }
    let k = block as i64;
    let Some(b) = read_request_guards(&v.guards) else {
        return false;
    };
    let (e, g) = (v.bounds[2].constant, &v.guards[2]);
    if !split_is(&v.guards[3], 1, pp) || !split_is(&v.guards[4], -1, pp)
        || !check_is_constant_linear(&v.bounds[2], e as i128) || g.words.len() != 3 {
        return false;
    }
    let lens = TableAt { buf: g.words[0].1.buffer.0, at: g.words[0].1.index.constant };
    let ok = dim_term_is(&g.linear, -k, -k, 1) && g.words[0].0 == 1 && g.words[1].0 == -1
        && g.words[2].0 == 1 && table_is(&g.words[0].1, lens, 0, 3) && table_is(
        &g.words[1].1,
        b,
        1,
        3,
    ) && table_is(&g.words[2].1, b, 0, 3);
    if ok {
        proof {
            let r = TokenStarts { b, s, pp: pp as int, n: 0 };
            // The count's own table is not read: the lengths stand in its place.
            let ends = Some(ClosedAt { block: k, closed: lens });
            let f = ReadForm { r, lens, token_count_param: 0, l: 0, e: e as int, c: 0, ends };
            lemma_shape(*v, r);
            assert(g.den().words =~= older_guard(f).words) by {
                assert(g.den().words[0] == (g.words@[0].0 as int, g.words@[0].1.den()));
                assert(g.den().words[1] == (g.words@[1].0 as int, g.words@[1].1.den()));
                assert(g.den().words[2] == (g.words@[2].0 as int, g.words@[2].1.den()));
            }
            reveal(shows_older_blocks);
            assert(older_form(f, v.den())) by {
                reveal(ViewData::den);
            }
        }
    }
    ok
}

} // verus!
#[cfg(test)]
mod tests {
    use super::check_older_blocks;
    use coral_plan_ir::data::{AffineData, LinearData, VarData, ViewData, WordData};
    use coral_plan_ir::ids::{BufferIx, ParamIx};
    use coral_spec::model::value::WordKindData;

    /// The step's block, with the starts and the lengths of the requests, and the parameters that
    /// count the rows and the requests.
    const TABLES: BufferIx = BufferIx(3);
    const STARTS: i64 = 40;
    const LENGTHS: i64 = 9;
    const REQUESTS: u64 = 1;

    fn lin(constant: i64, terms: &[(i64, u64)]) -> LinearData {
        LinearData {
            constant,
            terms: terms.iter().map(|t| (t.0, VarData::Dim(t.1))).collect(),
            stride_terms: vec![],
        }
    }

    fn param(p: u64) -> LinearData {
        LinearData {
            constant: 0,
            terms: vec![(1, VarData::Param(ParamIx(p)))],
            stride_terms: vec![],
        }
    }

    fn of_request(k: i64, at: i64) -> (i64, WordData) {
        let word = WordData {
            buffer: TABLES,
            index: lin(at, &[(1, 3)]),
            kind: WordKindData::I32,
        };
        (k, word)
    }

    /// The view of a port with the blocks of `k` places from before the record, `rows` to a page.
    fn older(k: i64, rows: i64) -> ViewData {
        let term = |linear, words| AffineData { linear, words };
        ViewData {
            rank: 6,
            bounds: vec![
                param(0),
                lin(320, &[]),
                lin(64, &[]),
                param(REQUESTS),
                lin(320 / rows, &[]),
                lin(rows, &[]),
            ],
            guards: vec![
                term(lin(0, &[(1, 0)]), vec![of_request(-1, STARTS)]),
                term(lin(-1, &[(-1, 0)]), vec![of_request(1, STARTS + 1)]),
                term(
                    lin(-k, &[(-k, 1)]),
                    vec![
                        of_request(1, LENGTHS),
                        of_request(-1, STARTS + 1),
                        of_request(1, STARTS),
                    ],
                ),
                term(lin(0, &[(1, 1), (-rows, 4), (-1, 5)]), vec![]),
                term(lin(0, &[(-1, 1), (rows, 4), (1, 5)]), vec![]),
            ],
            cells: vec![],
            write_units: vec![],
            codec: 0,
            lane: lin(0, &[]),
        }
    }

    /// The two makes of V4's stores: 32 blocks of 4 places to a page, and one of 128.
    #[test]
    fn a_read_of_older_blocks_is_told_by_its_guards() {
        for (k, rows) in [(4, 32), (128, 1)] {
            let v = older(k, rows);
            assert!(check_older_blocks(&v, k as u64, REQUESTS), "blocks of {k}");
            // The port's name counts blocks of another length, or another parameter the requests.
            assert!(!check_older_blocks(&v, k as u64 + 1, REQUESTS));
            assert!(!check_older_blocks(&v, k as u64, 0));
        }
    }

    /// One thing wrong at a time.
    #[test]
    fn a_read_with_another_guard_is_none_of_older_blocks() {
        type Change = (&'static str, fn(&mut ViewData));
        let changes: [Change; 11] = [
            ("one block too far", |v| v.guards[2].linear.constant = 0),
            ("one place too far", |v| v.guards[2].linear.constant = -3),
            ("the record's own too", |v| {
                v.guards[2].words[2] = of_request(1, STARTS + 1);
            }),
            ("another request's length", |v| {
                v.guards[2].words[0] = of_request(1, STARTS + 1);
                v.guards[2].words[0].1.index.terms[0].1 = VarData::Dim(0);
            }),
            ("a second table of starts", |v| {
                v.guards[2].words[1] = of_request(-1, STARTS + 7);
            }),
            ("a word less", |v| {
                v.guards[2].words.pop();
            }),
            ("a token of a later request", |v| {
                v.guards[1].words[0] = of_request(1, STARTS + 2);
            }),
            ("any request's token", |v| {
                v.guards[0].words.clear();
            }),
            ("a page further on", |v| {
                v.guards[4].linear.constant = 32;
            }),
            ("elements by the token", |v| v.bounds[2] = param(0)),
            ("a page of no rows", |v| v.bounds[5] = lin(0, &[])),
        ];
        for (what, change) in changes {
            let mut v = older(4, 32);
            change(&mut v);
            assert!(!check_older_blocks(&v, 4, REQUESTS), "{what}");
        }
    }

    /// For each length before the step, the guard has the closed blocks and no other, and each
    /// block's page is one that the old length reaches.
    #[test]
    fn the_guard_ends_at_the_old_length() {
        for (k, rows) in [(4i64, 32i64), (128, 1)] {
            for old in 0..=600i64 {
                let there = |j: i64| -k - k * j + old >= 0;
                assert_eq!((0..=600).filter(|j| there(*j)).count() as i64, old / k);
                let pages = (old + 127) / 128;
                assert!((0..old / k).all(|j| j / rows < pages), "{old} by {k}");
            }
        }
    }

    /// The page of the last place of block `j`, for blocks of `k` places and pages of 128.
    fn page_of(k: u32, j: u32) -> u32 {
        (k * j + k - 1) / 128
    }

    /// With the right count every member's page is one that the length reaches, at each length.
    /// With one block more it is not where the last page is full of places: the second fact,
    /// `own - k * closed >= 0`, is what such a count breaks, and the only one of the three.
    #[test]
    fn a_count_too_large_by_one_leaves_the_pages() {
        for k in [4, 128] {
            for own in 1..=512u32 {
                let (pages, closed) = (own.div_ceil(128), own / k);
                assert!(
                    (0..closed).all(|j| page_of(k, j) < pages),
                    "blocks of {k}, own {own}"
                );
                assert!(k * (closed + 1) > own && k * (closed + 1) + k > own);
                assert_eq!(
                    page_of(k, closed) >= pages,
                    own % 128 == 0,
                    "blocks of {k}, own {own}"
                );
            }
        }
    }
}
