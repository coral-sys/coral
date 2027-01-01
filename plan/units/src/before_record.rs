//! **The positions before the record, and the record's own after them.** A unit that runs the whole
//! step computes itself what its tokens add to a request's chain. A port of it with the stored
//! positions of a request has those from before the record alone (`before_record_port`). Only an
//! operand that goes on with the unit's own values reads such a port (`Operand::Extended`,
//! `extends`), up to the token's own position (`up_to_token`). `key_forms` asks for it.
//!
//! **One form, whole text and window.** A layer that sees the last positions alone has one word
//! more in the count, `low[t]`, the first position that token `t` reads: its port has the stored
//! positions from there on. The word stands last, so the pin's word is the third with it or without
//! it. The whole text is the case without the word.
//!
//! **The sum is read off the port's third guard, and not off its count** (`port_cut`). The guard
//! says up to where the port has members, whatever stands in the count: the sum itself, or a word
//! of the host (`counted_rows`). A port of blocks of `k` positions has the same sum in it, and its
//! guard asks for a whole block of them (`member_block`).
//!
//! The port of a window has `window - (t - T[r]) - 1` members where the window is full, so in a
//! step of more rows than the window the sum can be below 0. Where the count is that sum, such a
//! step is refused by name (`find_step_past_window`). Where it is the host's word, it is 0 there.
use crate::key_forms::check_no_linear_part;
use crate::paged_read::dim_term_is;
use crate::point_terms::{copy_term, copy_word_term, number};
use crate::read_check::one_dim;
#[cfg(verus_keep_ghost)]
use crate::paged_read::dims_lin;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_factor_one;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_ir::facts::word_eq;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_pinned_at;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The operand reads port `p` and, after its members, values of the items up to its own.
// verus-lint: allow(no-new-open-spec): a field test, read by the names proof
pub open spec fn extends(o: Operand, p: int) -> bool {
    o matches Operand::Extended { init, .. } && init == p
}

/// The count of a read that has the positions before the record: three words, the length and the
/// end of the request's tokens and their first, and no number and not the token's
/// (`len[r] - T[r + 1] + T[r]`). Behind a window it has a fourth, the first position that the token
/// reads (`- low[t]`). Every read that ends at the token has the token's number in its count, or
/// one word.
// verus-lint: allow(no-new-open-spec): the names proof reads the count of members by it
pub open spec fn before_record(members: Affine) -> bool {
    &&& members.linear.constant == 0 && members.linear.terms.len() == 0
        && members.linear.stride_terms.len() == 0
    &&& members.words.len() == 3 || members.words.len() == 4
}

/// The sum that ends the members of a port: the words of its third guard, and no number.
// verus-lint: allow(no-new-open-spec): the names proof evaluates it
pub open spec fn port_cut(v: View) -> Affine {
    Affine { linear: lin_c(0), words: v.guards[2].words }
}

/// How many positions a member of the port stands for, by its third guard: member `j` ends at
/// position `k * j + k - 1`, from the first one that the port has.
// verus-lint: allow(no-new-open-spec): the names proof reads the length of a block from it
pub open spec fn member_block(v: View) -> int {
    -v.guards[2].linear.constant
}

/// The count is one word, with no number beside it.
// verus-lint: allow(no-new-open-spec): the names proof reads the count of members by it
pub open spec fn counts_by_word(members: Affine) -> bool {
    members.linear == lin_c(0) && members.words.len() == 1 && members.words[0].0 == 1
}

/// **A port with view `v` and count `members` has positions from before the record.** Its third
/// guard ends them by the sum `port_cut`, for whole blocks alone, and the count is that sum, or one
/// word. A read that ends at the token has the token's number in that guard, or one word.
// verus-lint: allow(no-new-open-spec): the names proof tells the reads apart by it
pub open spec fn counts_before(v: View, members: Affine) -> bool {
    &&& v.guards.len() >= 3 && before_record(port_cut(v)) && member_block(v) >= 1
    &&& v.guards[2].linear == dims_lin(-member_block(v), seq![(-member_block(v), 1)])
    &&& members == port_cut(v) && member_block(v) == 1 || counts_by_word(members)
}

/// Each word that a count before the record has beside those of the count up to the token stands in
/// it once: the pin's is added, and the first position that the token reads, if there is one, is
/// taken away.
// verus-lint: allow(no-new-open-spec): the names proof evaluates the count with it
pub open spec fn beside_words_once(members: Affine) -> bool {
    members.words[2].0 == 1 && (members.words.len() == 4 ==> members.words[3].0 == -1)
}

/// **The port has the positions of its request before the record.** Its sum is `port_cut`; what a
/// word in the place of the count has to be is asked of the contract (`counted_rows::word_said`).
/// With `c` the count of a read up
/// to the token `t`, its own position with it (`read_points::count_of`), and `t - T[r]` the first
/// guard of the port's pin, which says how many of the request's tokens the record runs before `t`,
/// the sum is `c - 1 - (t - T[r])`. The pin's word is the third, between the words of `c`
/// (`up_to_token`): the length and the end of the request's tokens before it, and behind it, for a
/// read through a window, the first position that the token reads, taken away.
// verus-lint: allow(no-new-open-spec): the names proof evaluates the count with it
pub open spec fn before_record_port(port: Port) -> bool {
    &&& counts_before(port.view, port.members)
    &&& beside_words_once(port_cut(port.view))
    &&& port.pin.get() matches Some(pin) && pin.guards.len() >= 1 && pin.guards[0] == (Affine {
        linear: dims_lin(0, seq![(1, 0)]),
        words: seq![(-1int, port_cut(port.view).words[2].1)],
    })
}

/// `before + (t - T[r]) + 1`, for the sum `before` of a port with the positions before the record
/// (`port_cut`): the count of the positions up to the token `t`, its own with them. It is
/// `before` without the word `T[r]`.
// verus-lint: allow(no-new-open-spec): the names proof evaluates it
pub open spec fn up_to_token(before: Affine) -> Affine {
    Affine { linear: dims_lin(1, seq![(1, 0)]), words: before.words.remove(2) }
}

/// The count of a port's read up to the token's own position, for a port with view `v` and count
/// `members`: for one that has the positions from before the record behind a window
/// (`counts_before`, with the word of the window), the count of the operand that goes on from it
/// (`up_to_token`). For every other port it is the port's own.
// verus-lint: allow(no-new-open-spec): the names proof takes the first position of a windowed read from it
pub open spec fn members_to_own(v: View, members: Affine) -> Affine {
    if counts_before(v, members) && port_cut(v).words.len() == 4 {
        up_to_token(port_cut(v))
    } else {
        members
    }
}

/// `before_record`, both ways.
pub fn check_before_record(members: &AffineData) -> (ok: bool)
    ensures
        ok == before_record(members.den()),
{
    assert(members.den().words.len() == members.words@.len());
    check_no_linear_part(members) && (members.words.len() == 3 || members.words.len() == 4)
}

/// `counts_before`, both ways: how many positions a member stands for, if the port has those from
/// before the record.
pub fn find_member_block(v: &ViewData, members: &AffineData) -> (r: Option<u64>)
    ensures
        r matches Some(k) ==> counts_before(v.den(), members.den()) && k == member_block(v.den()),
        r is None ==> !counts_before(v.den(), members.den()),
{
    proof {
        reveal(ViewData::den);
    }
    if v.guards.len() < 3 {
        return None;
    }
    let end = &v.guards[2];
    let ghost (g, m) = (end.den(), members.den());
    assert(v.den().guards[2] == g);
    assert(g.words.len() == end.words@.len() && m.words.len() == members.words@.len());
    if end.words.len() != 3 && end.words.len() != 4 {
        return None;
    }
    let c = end.linear.constant;
    if c >= 0 || !linear_eq(&end.linear, &one_dim(c, c, 1)) {
        return None;
    }
    let block = (-(c as i128)) as u64;
    if !check_no_linear_part(members) {
        return None;
    }
    assert(m.linear == lin_c(0)) by {
        assert(m.linear.terms =~= Seq::empty() && m.linear.stride_terms =~= Seq::empty());
    }
    if members.words.len() == 1 {
        assert(m.words[0] == (members.words@[0].0 as int, members.words@[0].1.den()));
        if members.words[0].0 == 1 {
            return Some(block);
        }
        return None;
    }
    if block != 1 || members.words.len() != end.words.len() {
        assert(block == 1 ==> m.words.len() != g.words.len());
        return None;
    }
    let mut cut = copy_term(end);
    cut.linear = number(0);
    assert(cut.den().words =~= g.words);
    if affine_eq(members, &cut) {
        Some(block)
    } else {
        None
    }
}

/// `before_record_port`, soundly.
pub fn check_before_record_port(port: &PortData) -> (ok: bool)
    ensures
        ok ==> before_record_port(port.den()),
{
    if find_member_block(&port.view, &port.members).is_none() {
        return false;
    }
    proof {
        reveal(ViewData::den);
    }
    let cut = &port.view.guards[2];
    if cut.words[2].0 != 1 || (cut.words.len() == 4 && cut.words[3].0 != -1) {
        return false;
    }
    let first = &cut.words[2].1;
    let Some(pin) = &port.pin else { return false };
    if pin.guards.is_empty() {
        return false;
    }
    let g = &pin.guards[0];
    if !dim_term_is(&g.linear, 0, 1, 0) || g.words.len() != 1 || g.words[0].0 != -1 || !word_eq(
        &g.words[0].1,
        first,
    ) {
        return false;
    }
    proof {
        lemma_pinned(pin.den());
        let (d, w) = (port.den(), pin.den().guards[0]);
        assert(d.view.guards[2] == cut.den());
        assert(port_cut(d.view).words[2] == (1int, first.den()));
        assert(cut.words@.len() == 4 ==> port_cut(d.view).words[3].0 == cut.words@[3].0 as int);
        assert(w == g.den());
        assert(g.den().words =~= seq![(-1int, first.den())]);
    }
    true
}

/// The two words are one, with one factor.
fn check_same_word(a: &(i64, WordData), b: &(i64, WordData)) -> (ok: bool)
    ensures
        ok ==> a.0 == b.0 && a.1.den() == b.1.den(),
{
    a.0 == b.0 && word_eq(&a.1, &b.1)
}

/// `up_to_token` of a count with three words or four, soundly.
pub fn check_up_to_token(a: &AffineData, before: &AffineData) -> (ok: bool)
    ensures
        ok ==> a.den() == up_to_token(before.den()),
{
    let n = before.words.len();
    if n != 3 && n != 4 || a.words.len() != n - 1 || !dim_term_is(&a.linear, 1, 1, 0) {
        return false;
    }
    if !check_same_word(&a.words[0], &before.words[0]) || !check_same_word(
        &a.words[1],
        &before.words[1],
    ) {
        return false;
    }
    if n == 4 && !check_same_word(&a.words[2], &before.words[3]) {
        return false;
    }
    proof {
        let (d, e) = (a.den().words, before.den().words);
        assert(d[0] == (a.words@[0].0 as int, a.words@[0].1.den()));
        assert(d[1] == (a.words@[1].0 as int, a.words@[1].1.den()));
        assert(e[0] == (before.words@[0].0 as int, before.words@[0].1.den()));
        assert(e[1] == (before.words@[1].0 as int, before.words@[1].1.den()));
        if n == 4 {
            assert(d[2] == (a.words@[2].0 as int, a.words@[2].1.den()));
            assert(e[3] == (before.words@[3].0 as int, before.words@[3].1.den()));
        }
        assert(d =~= e.remove(2));
    }
    true
}

/// The data of `up_to_token`, for a count of four words.
pub(crate) fn up_to_token_data(before: &AffineData) -> (r: AffineData)
    requires
        before.words@.len() == 4,
    ensures
        r.den() == up_to_token(before.den()),
{
    let linear = LinearData {
        constant: 1,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: Vec::new(),
    };
    assert(linear.den().terms =~= dims_lin(1, seq![(1, 0)]).terms);
    assert(linear.den().stride_terms =~= Seq::empty());
    let w = &before.words;
    let words =
        vec![
        (w[0].0, copy_word_term(&w[0].1)),
        (w[1].0, copy_word_term(&w[1].1)),
        (w[3].0, copy_word_term(&w[3].1)),
    ];
    let r = AffineData { linear, words };
    proof {
        let (d, e) = (r.den().words, before.den().words);
        assert(e.len() == 4 && d.len() == 3);
        assert(d[0] == e[0] && d[1] == e[1] && d[2] == e[3]);
        assert(d =~= e.remove(2));
    }
    r
}

/// Which word of the count up to the token is which of the count before the record: the pin's is
/// left out.
proof fn lemma_up_to_token_words(members: Affine)
    requires
        members.words.len() >= 3,
    ensures
        up_to_token(members).words.len() == members.words.len() - 1,
        forall|t: int|
            0 <= t < members.words.len() - 1 ==> #[trigger] up_to_token(members).words[t]
                == members.words[if t < 2 {
                t
            } else {
                t + 1
            }],
{
}

/// `up_to_token` at one point: the count before the record, the pin's first guard and one.
pub(crate) proof fn lemma_up_to_token_value(m: Mem, args: Args, port: Port, i: int, q: int)
    requires
        before_record_port(port),
        eval_affine(m, args, pin_point(i, 0, q), port_cut(port.view)) is Some,
    ensures
        eval_affine(m, args, pin_point(i, 0, q), port.pin.get()->Some_0.guards[0]) is Some,
        eval_affine(m, args, pin_point(i, 0, q), up_to_token(port_cut(port.view))) == Some(
            eval_affine(m, args, pin_point(i, 0, q), port_cut(port.view))->Some_0 + eval_affine(
                m,
                args,
                pin_point(i, 0, q),
                port.pin.get()->Some_0.guards[0],
            )->Some_0 + 1,
        ),
{
    hide(word_value);
    let pt = pin_point(i, 0, q);
    let cut = port_cut(port.view);
    let (all, ws) = (up_to_token(cut), cut.words);
    let g = port.pin.get()->Some_0.guards[0];
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 5);
    let ts = seq![(1int, Var::Dim(DimId(0)))];
    assert(all.linear.terms =~= ts && g.linear.terms =~= ts);
    assert(var_val(args, pt, ts[0].1) == Some(i));
    lemma_up_to_token_words(cut);
    assert(all.words[0] == ws[0] && all.words[1] == ws[1]);
    assert(ws.len() == 4 ==> all.words[2] == ws[3]);
    assert(g.words.len() == 1 && g.words[0] == (-1int, ws[2].1));
    assert(1 * i == i);
    lemma_factor_one(ws[2].0, word_value(m, args, pt, ws[2].1)->Some_0);
}

/// The count up to the token reads no coordinate but the item and the pinned one, if the port's
/// does not.
pub(crate) proof fn lemma_up_to_token_pinned(members: Affine)
    requires
        members.words.len() >= 3,
        affine_pinned(members, 1),
    ensures
        affine_pinned(up_to_token(members), 1),
{
    lemma_up_to_token_words(members);
    let all = up_to_token(members);
    assert forall|t: int| 0 <= t < all.words.len() implies linear_pinned(
        (#[trigger] all.words[t]).1.index,
        1,
    ) by {
        let u = if t < 2 {
            t
        } else {
            t + 1
        };
        assert(all.words[t] == members.words[u]);
    }
}

/// **What an extended operand counts**, where the port's sum has a value at item `i` and the pinned
/// coordinate `q` of it: the sum, the tokens of the request that the record runs before the item,
/// and the item. With `init` the port, it is the operand's `carry_eval`.
pub proof fn lemma_up_to_token(m: Mem, args: Args, port: Port, i: int, q: int)
    requires
        before_record_port(port) && affine_pinned(port_cut(port.view), 1),
        port.pin.get() matches Some(pin) && pinned_at(m, args, pin, i) == Some(q),
        eval_affine(m, args, pin_point(i, 0, q), port_cut(port.view)) is Some,
    ensures
        affine_pinned(up_to_token(port_cut(port.view)), 1),
        port.pin.get() matches Some(pin) && eval_affine(
            m,
            args,
            pin_point(i, 0, q),
            pin.guards[0],
        ) matches Some(d) && d >= 0 && pin_eval(
            m,
            args,
            port.pin,
            seq![i],
            up_to_token(port_cut(port.view)),
        ) == Some(eval_affine(m, args, pin_point(i, 0, q), port_cut(port.view))->Some_0 + d + 1),
{
    hide(eval_affine);
    let pin = port.pin.get()->Some_0;
    assert(seq![i].len() == 1 && seq![i][0] == i);
    lemma_pinned_at(m, args, pin, i, q);
    assert(pin_hit(m, args, pin, i, q));
    lemma_up_to_token_value(m, args, port, i, q);
    lemma_up_to_token_pinned(port_cut(port.view));
}

// ---------------------------------------------------------------- A step longer than the window
/// Why a unit is refused whose items can be more than the members of a window that it reads
/// through: a fixed phrase, asserted by its negative control. The rule of points refuses it too,
/// since the port's count can then be negative, but names no cause.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const STEP_PAST_WINDOW: &'static str =
    "a step of more rows than the window of an attention in it";

/// If port `p` has the positions before the record from the start of a window on, `rows` is no more
/// than the window, which is the bound of the port's members. A port that counts by a word of the
/// host is not asked: its word is 0 where the sum is below it (`counted_rows`).
#[verifier::opaque]
pub open spec fn step_in_window(p: PortData, rows: i64) -> bool {
    before_record(p.members.den()) && p.members.words@.len() == 4 ==> p.view.bounds@.len() >= 2
        && rows <= p.view.bounds@[1].constant
}

/// The first port whose window is shorter than a step of `rows` rows. All rows of the step count,
/// not those of one request.
pub fn find_step_past_window(k: &ContractData, rows: i64, steps: &mut u64) -> (r: Option<usize>)
    ensures
        r matches Some(p) ==> p < k.inputs@.len() && !step_in_window(k.inputs@[p as int], rows),
        r is None ==> forall|p: int|
            0 <= p < k.inputs@.len() ==> #[trigger] step_in_window(k.inputs@[p], rows),
{
    proof {
        reveal(step_in_window);
    }
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len(),
            forall|x: int| 0 <= x < p ==> #[trigger] step_in_window(k.inputs@[x], rows),
        decreases k.inputs@.len() - p,
    {
        proof {
            reveal(step_in_window);
        }
        let port = &k.inputs[p];
        if port.members.words.len() == 4 && check_before_record(&port.members) {
            *steps = steps.saturating_add(1);
            if port.view.bounds.len() < 2 || rows > port.view.bounds[1].constant {
                return Some(p);
            }
        }
        p += 1;
    }
    None
}

} // verus!
