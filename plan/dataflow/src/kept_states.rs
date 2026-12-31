//! **The kind of recurrent states** ([`KeptStates`]), a plugin of `stores::StoreSpec`: which entry
//! facts are about a state, which words of a plan speak of the store (`words_of_plan`), and that
//! every plan keeps every state (`states_kept`). A plan that copies a state finds it by its
//! record's numbers: such a fact is one whole unit of a kept state (`recurrent_state_copies`),
//! whether the plan copies it off the card or back.
//!
//! The words are read off the plan: `from`, `has` and the row starts off its first entry fact about
//! a state, the GPU's copy of `to` off its first exit fact about one, and the upload is the first
//! event that writes the copy. So where a plan leaves several states a batched request, its exit
//! facts stand in the order of the row's steps; its kernels may list their writes in any. Both
//! blocks have one layout, so each word stands at one place in the two. The first ones speak for
//! all: every other state's facts and writes are then compared with the same words.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use coral_plan_analysis::event_tiles::EventTiles;
use crate::restored_unit_check::{
    any_number_x, device_unit_param_x, check_number_in, check_plan_stores_in_device_unit,
};
#[cfg(verus_keep_ghost)]
use crate::restored_unit::{by_number, device_unit_cells, number_in};
use crate::page_copies::CopyAt;
use crate::kept_state::{RowStarts, StateCopy, StateWords};
use crate::recurrent_state_copies::{check_state_copies, state_by_params_x, find_device_state_params};
#[cfg(verus_keep_ghost)]
use crate::recurrent_state_copies::{
    device_state_form, state_by_params, says_unit, state_copies_followed, unit_restored, unit_said,
    units_in,
};
#[cfg(verus_keep_ghost)]
use crate::kept_state::*;
use crate::kept_state_check::state_fact_x;
#[cfg(verus_keep_ghost)]
use crate::kept_state_check::state_fact;
use crate::cache_writers::EventAt;
use crate::kept_state_writes::check_plan_by_unit;
#[cfg(verus_keep_ghost)]
use crate::kept_state_writes::writes_of_words;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{leaves, marked, same_buffers};
use crate::kept_stated::{check_fact_cells_unwritten, check_same_buffers, written_allocs};
#[cfg(verus_keep_ghost)]
use crate::kept_cells::{about, stores_listed};
use crate::kept_cells_check::check_exit_fact_about;
#[cfg(verus_keep_ghost)]
use crate::kept_covers::{in_pages, names_page, paged, two_coordinates};
#[cfg(verus_keep_ghost)]
use crate::kept_whole::off_host;
use crate::kept_whole::off_host_x;
#[cfg(verus_keep_ghost)]
use crate::kept_unit::*;
#[cfg(verus_keep_ghost)]
use crate::kept_unit_kind::*;
use crate::kept_cache_writes::PagedCacheLayoutData;
use crate::stores::StoreSpec;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_graph_ir::plugin::list::Named;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::{affine_eq, linear_eq};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::reach_sound::den_ok;
use coral_plan_units::bindings::node_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_const;
use coral_plan_units::key_forms::{check_is_constant, KeyParts};
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: an entry fact about a state has not the form, or not the words of its plan's first one
/// (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_STATE_READ: &'static str =
    "an entry fact about a recurrent state does not read, for each batched request that has one, the state before in the unit that the row's word names";

/// Refused: a plan does not leave the state (`values` = the entry fact's plan and index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_STATE_LEFT: &'static str =
    "a plan does not say, once for each state that a batched request leaves, that it lies in the unit that the row's word names";

/// Refused: a plan restores the model's states, and not all of them into the unit of one number and
/// under one name (`values` = the entry fact's plan and index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_STATE_PART: &'static str =
    "a plan restores one recurrent state into another unit, or as another step's, than the model's other states";

/// Refused: a state in host memory (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_STATE_HOST: &'static str =
    "a recurrent state lies in host memory, whose buffers have no fixed address";

/// Refused: an event writes into the states' buffers in another way (`values` = the event's place
/// in its unit).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_STATE_WRITE: &'static str =
    "an event writes into a recurrent state's buffer at another place than the batched requests' words name, or before they are uploaded";

// ---------------------------------------------------------------- Which facts are about a state
/// The fact is about a state: of a request's step before (an entry fact), or of a step of its own
/// record (`last`, an exit fact), in a cell that one word finds, by the batched request alone. A
/// word that reads the page's number as well finds a page (`kept_covers::paged`), so no fact is of
/// both kinds.
#[verifier::opaque]
pub open spec fn about_state(a: AssertData, last: bool) -> bool {
    a matches AssertData::Stores { view, target } && is_const(
        target.group.den(),
        if last {
            -2
        } else {
            -3
        },
    ) && view.cells@.len() == 1 && view.cells@[0].offset.words@.len() == 1
        && view.cells@[0].offset.words@[0].1.index.terms@.len() < 2
}

/// A fact about a state is about no page: its one word reads at most one term, a page's entry two.
pub proof fn lemma_state_no_page(a: AssertData)
    requires
        about_state(a, false),
    ensures
        !paged(a),
{
    reveal(about_state);
    reveal(in_pages);
    reveal(two_coordinates);
    let v = a->Stores_view;
    let cs = cells_den(v.cells@);
    if in_pages(cs) {
        let (c, w) = choose|c: int, w: int|
            0 <= c < cs.len() && 0 <= w < cs[c].offset.words.len() && names_page(
                (#[trigger] cs[c].offset.words[w]).1,
            );
        assert(cs[c] == v.cells@[0].den());
        assert(cs[c].offset.words[w].1 == v.cells@[0].offset.words@[0].1.den());
    }
}

/// `about_state`, decided.
pub fn about_state_x(a: &AssertData, last: bool) -> (r: bool)
    ensures
        r == about_state(*a, last),
{
    proof {
        reveal(about_state);
    }
    match a {
        AssertData::Stores { view, target } => check_is_constant(
            &target.group,
            if last {
                -2
            } else {
                -3
            },
        ) && view.cells.len() == 1 && view.cells[0].offset.words.len() == 1
            && view.cells[0].offset.words[0].1.index.terms.len() < 2,
        _ => false,
    }
}

/// The first such fact from place `i` on.
// verus-lint: allow(no-new-open-spec): a search along a list, which its running form unfolds
pub open spec fn state_at(xs: Seq<AssertData>, last: bool, i: int) -> Option<int>
    decreases xs.len() - i,
{
    if i < 0 || i >= xs.len() {
        None
    } else if about_state(xs[i], last) {
        Some(i)
    } else {
        state_at(xs, last, i + 1)
    }
}

fn find_state_at(xs: &Vec<AssertData>, last: bool) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> state_at(xs@, last, 0) == Some(i as int) && i < xs@.len()
            && about_state(xs@[i as int], last),
        r is None ==> state_at(xs@, last, 0) is None,
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            state_at(xs@, last, 0) == state_at(xs@, last, i as int),
        decreases xs@.len() - i,
    {
        if about_state_x(&xs[i], last) {
            return Some(i);
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------- The words of a plan
/// The first write view of the plan, from view `k` of event `j` of unit `u` on, whose first cell
/// lies in buffer `b`.
#[verifier::opaque]
pub open spec fn write_at(d: DeploymentData, p: int, b: u64, u: int, j: int, k: int) -> Option<
    (int, int, int),
>
    decreases
            d.plans@[p].units@.len() - u,
            events_of(d, p, u).len() - j,
            events_of(d, p, u)[j].writes@.len() - k,
{
    let es = events_of(d, p, u);
    if u < 0 || j < 0 || k < 0 || u >= d.plans@[p].units@.len() {
        None
    } else if j >= es.len() {
        write_at(d, p, b, u + 1, 0, 0)
    } else if k >= es[j].writes@.len() {
        write_at(d, p, b, u, j + 1, 0)
    } else if es[j].writes@[k].write_units@.len() > 0 && es[j].writes@[k].write_units@[0].buffer.0
        == b {
        Some((u, j, k))
    } else {
        write_at(d, p, b, u, j, k + 1)
    }
}

/// The events of a unit; none, where its contract is not there.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn events_of(d: DeploymentData, p: int, u: int) -> Seq<EventData> {
    let c = d.plans@[p].units@[u].contract.0;
    if c < d.contracts@.len() {
        d.contracts@[c as int].events@
    } else {
        Seq::empty()
    }
}

fn find_write_at(d: &DeploymentData, p: usize, b: u64) -> (r: Option<EventAt>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Some(x) ==> (write_at(*d, p as int, b, 0, 0, 0) matches Some(w) && x.0 == w.0
            && x.1 == w.1),
        r is None ==> write_at(*d, p as int, b, 0, 0, 0) is None,
{
    proof {
        reveal_with_fuel(write_at, 2);
    }
    let us = &d.plans[p].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            p < d.plans@.len() && *us == d.plans@[p as int].units && u <= us@.len(),
            write_at(*d, p as int, b, 0, 0, 0) == write_at(*d, p as int, b, u as int, 0, 0),
        decreases us@.len() - u,
    {
        proof {
            reveal_with_fuel(write_at, 2);
        }
        let c = us[u].contract.0;
        if c < d.contracts.len() as u64 {
            let es = &d.contracts[c as usize].events;
            let mut j: usize = 0;
            while j < es.len()
                invariant
                    p < d.plans@.len() && *us == d.plans@[p as int].units && u < us@.len() && c
                        == us@[u as int].contract.0 && c < d.contracts@.len(),
                    es@ == events_of(*d, p as int, u as int) && j <= es@.len(),
                    write_at(*d, p as int, b, 0, 0, 0) == write_at(
                        *d,
                        p as int,
                        b,
                        u as int,
                        j as int,
                        0,
                    ),
                decreases es@.len() - j,
            {
                proof {
                    reveal_with_fuel(write_at, 2);
                }
                let ws = &es[j].writes;
                let mut k: usize = 0;
                while k < ws.len()
                    invariant
                        p < d.plans@.len() && *us == d.plans@[p as int].units && u < us@.len() && c
                            == us@[u as int].contract.0 && c < d.contracts@.len(),
                        es@ == events_of(*d, p as int, u as int) && j < es@.len() && *ws
                            == es@[j as int].writes && k <= ws@.len(),
                        write_at(*d, p as int, b, 0, 0, 0) == write_at(
                            *d,
                            p as int,
                            b,
                            u as int,
                            j as int,
                            k as int,
                        ),
                    decreases ws@.len() - k,
                {
                    proof {
                        reveal_with_fuel(write_at, 2);
                    }
                    if !ws[k].write_units.is_empty() && ws[k].write_units[0].buffer.0 == b {
                        assert(write_at(*d, p as int, b, u as int, j as int, k as int) == Some(
                            (u as int, j as int, k as int),
                        ));
                        return Some((u, j));
                    }
                    k += 1;
                }
                j += 1;
            }
        }
        u += 1;
    }
    None
}

/// The place that a word is read from, for batched request 0.
// verus-lint: allow(no-new-open-spec): two fields
pub open spec fn table_of(w: WordData) -> TableAt {
    TableAt { buf: w.buffer.0, at: w.index.constant }
}

/// The word that finds the fact's cell.
// verus-lint: allow(no-new-open-spec): one field
pub open spec fn cell_word(a: AssertData) -> WordData {
    a->Stores_view.cells@[0].offset.words@[0].1
}

/// What an entry fact names beside its cell: the word of its first guard, the parameter that counts
/// the batched requests, and the last unit that its third guard speaks of. `None`: it has them not.
// verus-lint: allow(no-new-open-spec): two lookups
pub open spec fn guard_word(a: AssertData) -> Option<(WordData, u64, i64)> {
    let v = a->Stores_view;
    if v.guards@.len() > 0 && v.guards@[0].words@.len() == 1 && v.bounds@.len() > 0
        && v.bounds@[0].terms@.len() == 1 && v.bounds@[0].terms@[0].1 is Param {
        Some(
            (
                v.guards@[0].words@[0].1,
                v.bounds@[0].terms@[0].1->Param_0.0,
                if v.guards@.len() == 3 {
                    v.guards@[2].linear.constant
                } else {
                    i64::MAX
                },
            ),
        )
    } else {
        None
    }
}

/// The table of row starts that an entry fact's name reads, by its place; a name without a word
/// speaks of batched requests that run one step each. The fact's check compares the name whole.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn starts_word(a: AssertData) -> RowStarts {
    let ws = a->Stores_target.index.words@;
    if ws.len() == 1 {
        Some((table_of(ws[0].1), ws[0].1.kind))
    } else {
        None
    }
}

/// The table by which an exit fact names a state on the way: that of its name's one word, where the
/// second of its two guards has the same word in front. A fact about a state after a step has the
/// row's first in its name and the next row's in front of its guard. The fact's check compares both
/// whole.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn cut_word(a: AssertData) -> RowStarts {
    let (ws, gs) = (a->Stores_target.index.words@, a->Stores_view.guards@);
    if ws.len() == 1 && gs.len() == 2 && gs[1].words@.len() == 2 && gs[1].words@[0].1.buffer.0
        == ws[0].1.buffer.0 && gs[1].words@[0].1.index.constant == ws[0].1.index.constant
        && ws[0].1.index.constant > i64::MIN {
        Some(
            (
                TableAt { buf: ws[0].1.buffer.0, at: (ws[0].1.index.constant - 1) as i64 },
                ws[0].1.kind,
            ),
        )
    } else {
        None
    }
}

/// `cut_word`, computed.
fn compute_cut_word(v: &ViewData, name: &AffineData, Ghost(a): Ghost<AssertData>) -> (r: RowStarts)
    requires
        a is Stores && a->Stores_view == *v && a->Stores_target.index == *name,
    ensures
        r == cut_word(a),
{
    if name.words.len() != 1 || v.guards.len() != 2 || v.guards[1].words.len() != 2 {
        return None;
    }
    let (w, g) = (&name.words[0].1, &v.guards[1].words[0].1);
    if g.buffer.0 != w.buffer.0 || g.index.constant != w.index.constant || w.index.constant
        == i64::MIN {
        return None;
    }
    Some((TableAt { buf: w.buffer.0, at: w.index.constant - 1 }, w.kind))
}

/// How many exit facts from place `i` on are about a state of node `n`: how many states of one
/// value a batched request leaves.
// verus-lint: allow(no-new-open-spec): a count along a list, which its running form unfolds
pub open spec fn states_left(xs: Seq<AssertData>, n: GraphNodeId, i: int) -> int
    decreases xs.len() - i,
{
    if i < 0 || i >= xs.len() {
        0
    } else {
        states_left(xs, n, i + 1) + if about_state(xs[i], true) && xs[i]->Stores_target.node.den()
            == n {
            1int
        } else {
            0
        }
    }
}

fn count_states_left(xs: &Vec<AssertData>, y: usize) -> (r: usize)
    requires
        y < xs@.len() && xs@[y as int] is Stores,
    ensures
        r == states_left(xs@, xs@[y as int]->Stores_target.node.den(), 0) && r <= xs@.len(),
{
    let ghost n = xs@[y as int]->Stores_target.node.den();
    let (mut i, mut c): (usize, usize) = (xs.len(), 0);
    while i > 0
        invariant
            i <= xs@.len() <= usize::MAX && c <= xs@.len() - i,
            y < xs@.len() && xs@[y as int] is Stores && n
                == xs@[y as int]->Stores_target.node.den(),
            c == states_left(xs@, n, i as int),
        decreases i,
    {
        i -= 1;
        let one = match (&xs[i], &xs[y]) {
            (
                AssertData::Stores { target, .. },
                AssertData::Stores { target: t, .. },
            ) => about_state_x(&xs[i], true) && node_eq(&target.node, &t.node),
            _ => false,
        };
        proof {
            reveal(about_state);
        }
        if one {
            c += 1;
        }
    }
    c
}

/// **The words by which plan `p` speaks of the store**, or `None`: it does not have the store.
#[verifier::opaque]
pub open spec fn words_of_plan(d: DeploymentData, p: int) -> Option<StateWords> {
    let pl = d.plans@[p];
    match (state_at(pl.entry@, false, 0), state_at(pl.exit@, true, 0)) {
        (Some(x), Some(y)) => {
            let (from, to) = (cell_word(pl.entry@[x]), cell_word(pl.exit@[y]));
            match (guard_word(pl.entry@[x]), write_at(d, p, to.buffer.0, 0, 0, 0)) {
                (Some(g), Some(up)) => if g.1 >= pl.frame.params@.len() {
                    None
                } else {
                    state_words(
                        (from, starts_word(pl.entry@[x]), cut_word(pl.exit@[y])),
                        g,
                        (to, up),
                        (
                            pl.frame.params@[g.1 as int].1,
                            states_left(pl.exit@, pl.exit@[y]->Stores_target.node.den(), 0),
                            pl.exit@[y]->Stores_view.guards@.len() == 2 && cut_word(
                                pl.exit@[y],
                            ) is None,
                        ),
                    )
                },
                _ => None,
            }
        },
        _ => None,
    }
}

/// The words put together, with how many batched requests there can be, how many states each
/// leaves, and whether the plan takes pieces: the first exit fact has two guards then, and no table
/// names a state on the way. The inbox has `to` and that table where the copy has them, and the
/// copy has `from` and `has` where the inbox has them.
#[verifier::opaque]
pub open spec fn state_words(
    f: (WordData, RowStarts, RowStarts),
    g: (WordData, u64, i64),
    c: (WordData, (int, int, int)),
    n: (i64, int, bool),
) -> Option<StateWords> {
    let (from, (most, keeps, pieces)) = (f.0, n);
    if c.1.0 <= u32::MAX && c.1.1 <= u32::MAX && 0 <= most <= u32::MAX && 0 < keeps <= u32::MAX {
        Some(
            StateWords {
                from: table_of(from),
                to: TableAt { buf: from.buffer.0, at: c.0.index.constant },
                has: table_of(g.0),
                copy: (
                    TableAt { buf: c.0.buffer.0, at: from.index.constant },
                    table_of(c.0),
                    TableAt { buf: c.0.buffer.0, at: g.0.index.constant },
                ),
                kind: from.kind,
                has_kind: g.0.kind,
                rows: most as u32,
                upload: (c.1.0 as u32, c.1.1 as u32),
                live: g.1,
                keeps: keeps as u32,
                pieces,
                last: g.2,
                starts: f.1,
                cut: match f.2 {
                    Some(c) => Some((TableAt { buf: from.buffer.0, at: c.0.at }, c.1)),
                    None => None,
                },
            },
        )
    } else {
        None
    }
}

fn compute_table_of(w: &WordData) -> (r: TableAt)
    ensures
        r == table_of(*w),
{
    TableAt { buf: w.buffer.0, at: w.index.constant }
}

/// `state_words`, computed. `at`: the fact's words `from` and `has` and the copy's `to`; `n`: the
/// batched requests, the states that each leaves, and whether there are pieces.
fn compute_state_words(
    at: (&WordData, &WordData, &WordData),
    rows: (RowStarts, RowStarts),
    lives: (u64, i64),
    up: EventAt,
    n: (i64, usize, bool),
    Ghost(k): Ghost<int>,
) -> (r: Option<StateWords>)
    ensures
        r == state_words(
            (*at.0, rows.0, rows.1),
            (*at.1, lives.0, lives.1),
            (*at.2, (up.0 as int, up.1 as int, k)),
            (n.0, n.1 as int, n.2),
        ),
{
    proof {
        reveal(state_words);
    }
    let ((from, has, c), (most, keeps, pieces)) = (at, n);
    if up.0 > u32::MAX as usize || up.1 > u32::MAX as usize || most < 0 || most > u32::MAX as i64
        || keeps == 0 || keeps > u32::MAX as usize {
        return None;
    }
    Some(
        StateWords {
            from: compute_table_of(from),
            to: TableAt { buf: from.buffer.0, at: c.index.constant },
            has: compute_table_of(has),
            copy: (
                TableAt { buf: c.buffer.0, at: from.index.constant },
                compute_table_of(c),
                TableAt { buf: c.buffer.0, at: has.index.constant },
            ),
            kind: from.kind,
            has_kind: has.kind,
            rows: most as u32,
            upload: (up.0 as u32, up.1 as u32),
            live: lives.0,
            keeps: keeps as u32,
            pieces,
            last: lives.1,
            starts: rows.0,
            #[allow(clippy::manual_map, reason = "Verus reads a plain match")]
            cut: match rows.1 {
                Some(c) => Some((TableAt { buf: from.buffer.0, at: c.0.at }, c.1)),
                None => None,
            },
        },
    )
}

/// `words_of_plan`, computed.
pub fn words_of_plan_x(d: &DeploymentData, p: usize) -> (r: Option<StateWords>)
    requires
        p < d.plans@.len(),
    ensures
        r == words_of_plan(*d, p as int),
{
    proof {
        reveal(words_of_plan);
        reveal(about_state);
    }
    let pl = &d.plans[p];
    let (x, y) = match (find_state_at(&pl.entry, false), find_state_at(&pl.exit, true)) {
        (Some(x), Some(y)) => (x, y),
        _ => return None,
    };
    let (rv, name, lv, left) = match (&pl.entry[x], &pl.exit[y]) {
        (
            AssertData::Stores { view: rv, target },
            AssertData::Stores { view: lv, target: left },
        ) => (rv, &target.index, lv, &left.index),
        _ => return None,
    };
    if rv.guards.is_empty() || rv.guards[0].words.len() != 1 || rv.bounds.is_empty()
        || rv.bounds[0].terms.len() != 1 {
        return None;
    }
    let live = match rv.bounds[0].terms[0].1 {
        VarData::Param(q) => q.0,
        _ => return None,
    };
    let (from, has) = (&rv.cells[0].offset.words[0].1, &rv.guards[0].words[0].1);
    let starts = if name.words.len() == 1 {
        Some((compute_table_of(&name.words[0].1), name.words[0].1.kind))
    } else {
        None
    };
    let last = if rv.guards.len() == 3 {
        rv.guards[2].linear.constant
    } else {
        i64::MAX
    };
    if live >= pl.frame.params.len() as u64 {
        return None;
    }
    let c = &lv.cells[0].offset.words[0].1;
    let up = find_write_at(d, p, c.buffer.0)?;
    let n = (pl.frame.params[live as usize].1, count_states_left(&pl.exit, y));
    let ghost k = write_at(*d, p as int, c.buffer.0, 0, 0, 0)->Some_0.2;
    let cut = compute_cut_word(lv, left, Ghost(pl.exit@[y as int]));
    let n = (n.0, n.1, lv.guards.len() == 2 && cut.is_none());
    compute_state_words((from, has, c), (starts, cut), (live, last), up, n, Ghost(k))
}

/// The list has a copy in buffer `b`.
// verus-lint: allow(no-new-open-spec): a search along a list, which its running form unfolds
pub open spec fn copy_at(l: Seq<StateCopy>, b: u64, i: int) -> Option<int>
    decreases l.len() - i,
{
    if i < 0 || i >= l.len() {
        None
    } else if l[i].buf == b {
        Some(i)
    } else {
        copy_at(l, b, i + 1)
    }
}

fn find_copy_at(l: &Vec<StateCopy>, b: u64) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> copy_at(l@, b, 0) == Some(i as int) && i < l@.len()
            && l@[i as int].buf == b,
        r is None ==> copy_at(l@, b, 0) is None,
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && copy_at(l@, b, 0) == copy_at(l@, b, i as int),
        decreases l@.len() - i,
    {
        if l[i].buf == b {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The copies that the first `n` exit facts of plan `p` name: the buffer of each one's word, once,
/// in the order in which they first come, with the first event that writes it. A buffer that
/// nothing writes is no copy, and a state that names it is refused.
pub closed spec fn copies_to(d: DeploymentData, p: int, n: nat) -> Seq<StateCopy>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let (l, e) = (copies_to(d, p, (n - 1) as nat), d.plans@[p].exit@[n - 1]);
        let b = cell_word(e).buffer.0;
        match (about_state(e, true) && copy_at(l, b, 0) is None, write_at(d, p, b, 0, 0, 0)) {
            (true, Some(up)) if up.0 <= u32::MAX && up.1 <= u32::MAX => l.push(
                StateCopy { buf: b, upload: (up.0 as u32, up.1 as u32) },
            ),
            _ => l,
        }
    }
}

/// **The copies of plan `p`'s words**, one for each GPU that has states.
// verus-lint: allow(no-new-open-spec): the list, whole
pub open spec fn copies_of_plan(d: DeploymentData, p: int) -> Seq<StateCopy> {
    copies_to(d, p, d.plans@[p].exit@.len())
}

/// `copies_of_plan`, computed.
pub fn copies_of_plan_x(d: &DeploymentData, p: usize) -> (r: Vec<StateCopy>)
    requires
        p < d.plans@.len(),
    ensures
        r@ == copies_of_plan(*d, p as int),
{
    let xs = &d.plans[p].exit;
    let mut l: Vec<StateCopy> = Vec::new();
    let mut n: usize = 0;
    assert(l@ =~= copies_to(*d, p as int, 0));
    while n < xs.len()
        invariant
            p < d.plans@.len() && *xs == d.plans@[p as int].exit && n <= xs@.len(),
            l@ == copies_to(*d, p as int, n as nat),
        decreases xs@.len() - n,
    {
        proof {
            reveal(about_state);
        }
        if about_state_x(&xs[n], true) {
            if let AssertData::Stores { view, .. } = &xs[n] {
                let b = view.cells[0].offset.words[0].1.buffer.0;
                if find_copy_at(&l, b).is_none() {
                    if let Some(up) = find_write_at(d, p, b) {
                        if up.0 <= u32::MAX as usize && up.1 <= u32::MAX as usize {
                            l.push(StateCopy { buf: b, upload: (up.0 as u32, up.1 as u32) });
                        }
                    }
                }
            }
        }
        assert(l@ == copies_to(*d, p as int, (n + 1) as nat));
        n += 1;
    }
    l
}

/// The copies of every plan.
// verus-lint: allow(no-new-open-spec): one function of the plan
pub open spec fn plan_copies(d: DeploymentData) -> PlanCopies {
    |p: int| copies_of_plan(d, p)
}

/// `w` are the words by which a state of plan `p` goes: the plan's, by one of its copies; none,
/// where the plan does not have the store.
#[verifier::opaque]
pub open spec fn state_goes_by(d: DeploymentData, p: int, w: Option<StateWords>) -> bool {
    match words_of_plan(d, p) {
        Some(t) => exists|c: int|
            0 <= c < copies_of_plan(d, p).len() && w == Some(
                by_copy(t, #[trigger] copies_of_plan(d, p)[c]),
            ),
        None => w is None,
    }
}

/// `by_copy`, computed.
pub fn compute_words_by_copy(t: &StateWords, c: &StateCopy) -> (r: StateWords)
    ensures
        r == by_copy(*t, *c),
{
    StateWords {
        copy: (
            TableAt { buf: c.buf, at: t.copy.0.at },
            TableAt { buf: c.buf, at: t.copy.1.at },
            TableAt { buf: c.buf, at: t.copy.2.at },
        ),
        upload: c.upload,
        ..*t
    }
}

/// The words by which the state in buffer `b` goes: by the copy that the first exit fact about a
/// state there names. `None`: it has no such fact or no such copy.
fn find_state_words_at(
    d: &DeploymentData,
    p: usize,
    t: &Option<StateWords>,
    l: &Vec<StateCopy>,
    b: u64,
) -> (r: Option<Option<StateWords>>)
    requires
        p < d.plans@.len() && *t == words_of_plan(*d, p as int) && l@ == copies_of_plan(
            *d,
            p as int,
        ),
    ensures
        r matches Some(w) ==> state_goes_by(*d, p as int, w),
{
    proof {
        reveal(state_goes_by);
    }
    let t = match t {
        Some(t) => t,
        None => return Some(None),
    };
    let xs = &d.plans[p].exit;
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            y <= xs@.len(),
            words_of_plan(*d, p as int) == Some(*t) && l@ == copies_of_plan(*d, p as int),
        decreases xs@.len() - y,
    {
        if about_state_x(&xs[y], true) {
            proof {
                reveal(about_state);
            }
            if let AssertData::Stores { view, .. } = &xs[y] {
                if view.cells[0].buffer.0 == b {
                    let c = find_copy_at(l, view.cells[0].offset.words[0].1.buffer.0)?;
                    let w = compute_words_by_copy(t, &l[c]);
                    assert(state_goes_by(*d, p as int, Some(w))) by {
                        reveal(state_goes_by);
                        assert(w == by_copy(*t, copies_of_plan(*d, p as int)[c as int]));
                    }
                    return Some(Some(w));
                }
            }
        }
        y += 1;
    }
    None
}

/// The words of every plan.
// verus-lint: allow(no-new-open-spec): one function of the plan
pub open spec fn plan_words(d: DeploymentData) -> PlanTables {
    |p: int| words_of_plan(d, p)
}

/// Plan `p` says one unit of every state that an entry fact of any plan reads, by the numbers `n`
/// of its record, or of none any.
#[verifier::opaque]
pub open spec fn states_said(d: DeploymentData, p: int, n: Option<CopyAt>) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && about_state(
            #[trigger] d.plans@[q].entry@[x],
            false,
        ) ==> unit_said(d, p, d.plans@[q].entry@[x], n)
}

/// It says one thing of them all.
#[verifier::opaque]
pub open spec fn says_one_unit(d: DeploymentData, p: int) -> bool {
    exists|n: Option<CopyAt>| #[trigger] states_said(d, p, n)
}

/// **A record that restores a state restores every state of the model**, each into the unit of the
/// same number and under the same name: a request goes on from all of them.
#[verifier::opaque]
pub open spec fn states_together(d: DeploymentData) -> bool {
    forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] says_one_unit(d, p)
}

/// **Every state that an entry fact of any plan reads is kept by every plan**, by the plans' words,
/// and lies on a device that is no host: such a buffer has one address in every record. And they
/// are restored together.
#[verifier::opaque]
pub open spec fn states_kept(d: DeploymentData) -> bool {
    states_together(d) && forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && about_state(
            #[trigger] d.plans@[q].entry@[x],
            false,
        ) ==> off_host(d, q, d.plans@[q].entry@[x]) && exists|f: UnitFacts| #[trigger]
            state_kept(d, q, d.plans@[q].entry@[x], f, plan_words(d), plan_copies(d))
}

// ---------------------------------------------------------------- One state, one plan
/// An entry fact about a state, and the units that it reads.
pub struct StateRead {
    /// Its plan.
    pub plan: usize,
    /// Its place among the plan's entry facts.
    pub fact: usize,
    /// The units.
    pub units: PagedCacheLayoutData,
}

impl StateRead {
    /// The fact.
    // verus-lint: allow(no-new-open-spec): one lookup
    pub open spec fn of(self, d: DeploymentData) -> AssertData {
        d.plans@[self.plan as int].entry@[self.fact as int]
    }
}

/// `r` names an entry fact about a state, which has the form with its plan's words.
#[verifier::opaque]
spec fn read_ok(d: DeploymentData, r: StateRead) -> bool {
    &&& r.plan < d.plans@.len() && r.fact < d.plans@[r.plan as int].entry@.len() && r.units.wf()
        && off_host(d, r.plan as int, r.of(d))
    &&& words_of_plan(d, r.plan as int) matches Some(t) && {
        let f = state_fact(r.of(d).den(), r.units, t, None);
        unit_form(f) && reads_by_tables(f, t)
    }
}

/// Plan `p` keeps the state that `r` reads, and `es` are its exit facts about it, by the words `w`.
#[verifier::opaque]
spec fn keeps_with(
    d: DeploymentData,
    r: StateRead,
    p: int,
    w: Option<StateWords>,
    es: Seq<UnitFact>,
) -> bool {
    &&& same_buffers(d, r.plan as int, p, r.of(d)) && unit_exits_are(
        d,
        p,
        r.of(d),
        r.units.den(),
        es,
        d.plans@[p].exit@.len() as int,
    )
    &&& es.len() == 0 ==> leaves(d, p, r.of(d))
    &&& exits_by_tables(es, w) && !by_number(d, p, r.units.den().layout.pool.0)
}

/// Plan `p` keeps it, and its events store into its units where they are told to; or it has no
/// tables and restores the state.
#[verifier::opaque]
spec fn plan_keeps_state(d: DeploymentData, r: StateRead, p: int) -> bool {
    restores_state(d, r, p) || exists|w: Option<StateWords>| #[trigger] keeps_by(d, r, p, w)
}

/// It restores the state by its record's numbers.
#[verifier::opaque]
spec fn restores_state(d: DeploymentData, r: StateRead, p: int) -> bool {
    words_of_plan(d, p) is None && by_number(d, p, r.units.den().layout.pool.0) && exists|k: CopyAt|
     #[trigger]
        unit_restored(d, r.plan as int, r.of(d), r.units.den(), p, k)
}

/// Plan `p` keeps the state by the words `w`, facts and writes alike.
#[verifier::opaque]
spec fn keeps_by(d: DeploymentData, r: StateRead, p: int, w: Option<StateWords>) -> bool {
    &&& state_goes_by(d, p, w) && exists|es: Seq<UnitFact>| #[trigger] keeps_with(d, r, p, w, es)
    &&& plan_by_unit(d.den(), p, r.units.den(), writes_of_words(w))
}

/// `same_unit_value` for two facts of the form with one cell each.
fn check_same_unit_value(a: &AssertData, e: &AssertData) -> (r: bool)
    ensures
        r ==> same_unit_value(a.den(), e.den()),
{
    proof {
        reveal(AssertData::den);
        reveal(ViewData::den);
        reveal(same_unit_value);
    }
    match (a, e) {
        (AssertData::Stores { view: v, target: t }, AssertData::Stores { view: w, target: u }) => {
            if v.cells.len() != 1 || w.cells.len() != 1 || v.rank != w.rank || v.bounds.len()
                != w.bounds.len() || v.bounds.len() as u64 != v.rank {
                return false;
            }
            let mut i: usize = 1;
            while i < v.bounds.len()
                invariant
                    v.bounds@.len() == w.bounds@.len() && 1 <= i,
                    forall|k: int|
                        1 <= k < i && k < v.bounds@.len() ==> #[trigger] v.bounds@[k].den()
                            == w.bounds@[k].den(),
                decreases v.bounds@.len() - i,
            {
                if !linear_eq(&v.bounds[i], &w.bounds[i]) {
                    return false;
                }
                i += 1;
            }
            node_eq(&t.node, &u.node) && affine_eq(&t.element, &u.element) && v.codec == w.codec
                && linear_eq(&v.lane, &w.lane) && linear_eq(
                &v.cells[0].offset.linear,
                &w.cells[0].offset.linear,
            )
        },
        _ => false,
    }
}

/// The exit facts of plan `p` about the state that `r` reads, each held against the form and the
/// words `t` by which the state goes: one for each state that a batched request leaves, in the
/// order of its words.
fn check_plan_keeps_state(
    d: &DeploymentData,
    r: &StateRead,
    p: usize,
    t: &Option<StateWords>,
    w: &Vec<bool>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        read_ok(*d, *r) && p < d.plans@.len(),
        marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
    ensures
        ok ==> exists|es: Seq<UnitFact>| #[trigger] keeps_with(*d, *r, p as int, *t, es),
{
    proof {
        reveal(read_ok);
    }
    let a = &d.plans[r.plan].entry[r.fact];
    let xs = &d.plans[p].exit;
    let b = r.units.layout.pool.0;
    if !matches!(a, AssertData::Stores { .. }) || !check_same_buffers(d, r.plan, p, a, steps) {
        return false;
    }
    count(steps, xs.len() as u64);
    let keeps = match t {
        Some(t) => t.keeps,
        None => 0,
    };
    let ghost mut es = Seq::<UnitFact>::empty();
    let mut n: u32 = 0;
    let mut y: usize = 0;
    proof {
        lemma_exits_start(*d, p as int, *a, r.units.den());
    }
    while y < xs.len()
        invariant
            p < d.plans@.len() && *xs == d.plans@[p as int].exit && a is Stores && *a == r.of(*d)
                && b == r.units.layout.pool.0,
            y <= xs@.len() && n == es.len() && n <= keeps,
            keeps == match *t {
                Some(t) => t.keeps,
                None => 0,
            },
            forall|j: int|
                0 <= j < es.len() ==> *t is Some && leaves_by_tables(
                    #[trigger] es[j],
                    (*t)->Some_0,
                    j,
                ),
            unit_exits_are(*d, p as int, *a, r.units.den(), es, y as int),
            forall|i: int| 0 <= i < y ==> !number_in(#[trigger] xs@[i], b as nat),
        decreases xs@.len() - y,
    {
        if check_number_in(&xs[y], b) {
            return false;
        }
        if check_exit_fact_about(a, &xs[y], b) {
            let c = match t {
                Some(t) if n < keeps => state_fact_x(&xs[y], t, Some(n)),
                _ => return false,
            };
            let c = match c {
                Some(c) => c,
                None => return false,
            };
            if !c.same(&r.units) || !check_same_unit_value(a, &xs[y]) {
                return false;
            }
            proof {
                let g = state_fact(xs@[y as int].den(), c, (*t)->Some_0, Some(n));
                lemma_exits_push(*d, p as int, *a, r.units.den(), es, g, y as int);
                es = es.push(g);
            }
            n += 1;
        } else {
            proof {
                lemma_exits_skip(*d, p as int, *a, r.units.den(), es, y as int);
            }
        }
        y += 1;
    }
    if n != keeps || t.is_some() && n == 0 {
        return false;
    }
    if let Some(t) = t {
        if t.cut.is_some() && (t.keeps != 2 || t.starts.is_none()) {
            return false;
        }
    }
    if n == 0 && !check_fact_cells_unwritten(d, p, a, w, steps) {
        return false;
    }
    proof {
        assert(exits_by_tables(es, *t)) by {
            reveal(exits_by_tables);
        }
        assert(keeps_with(*d, *r, p as int, *t, es)) by {
            reveal(by_number);
            reveal(keeps_with);
        }
    }
    true
}

// ---------------------------------------------------------------- Every state
/// Entry fact `x` of plan `q` is on the list.
#[verifier::opaque]
pub(crate) open spec fn on_list(l: Seq<StateRead>, q: int, x: int) -> bool {
    exists|i: int| 0 <= i < l.len() && (#[trigger] l[i]).plan == q && l[i].fact == x
}

/// One more on the list.
proof fn lemma_listed_more(l: Seq<StateRead>, r: StateRead)
    ensures
        on_list(l.push(r), r.plan as int, r.fact as int),
        forall|q: int, x: int| on_list(l, q, x) ==> #[trigger] on_list(l.push(r), q, x),
{
    reveal(on_list);
    let m = l.push(r);
    assert(m[l.len() as int] == r);
    assert forall|q: int, x: int| on_list(l, q, x) implies #[trigger] on_list(m, q, x) by {
        let i = choose|i: int| 0 <= i < l.len() && (#[trigger] l[i]).plan == q && l[i].fact == x;
        assert(m[i] == l[i]);
    }
}

fn refuse_state(cause: &'static str, q: usize, unit: Option<usize>, values: Vec<i64>) -> (r:
    Refusal) {
    let site = Site {
        plan: Some(q as u64),
        unit: unit.map(|u| UnitIx(u as u64)),
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Refusal::Failed { rule: Rule::ReachingDefs, cause, site, values }
}

/// Every entry fact about a state, with its units, or the refusal of the first that has not the
/// form.
fn state_reads(d: &DeploymentData, ws: &Vec<Option<StateWords>>, steps: &mut u64) -> (r: Result<
    Vec<StateRead>,
    Refusal,
>)
    requires
        ws@.len() == d.plans@.len(),
        forall|p: int| 0 <= p < ws@.len() ==> #[trigger] ws@[p] == words_of_plan(*d, p),
    ensures
        r matches Ok(l) ==> forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
        r matches Ok(l) ==> forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && about_state(
                #[trigger] d.plans@[q].entry@[x],
                false,
            ) ==> on_list(l@, q, x),
{
    let mut l: Vec<StateRead> = Vec::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && ws@.len() == d.plans@.len(),
            forall|p: int| 0 <= p < ws@.len() ==> #[trigger] ws@[p] == words_of_plan(*d, p),
            forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
            forall|p: int, x: int|
                0 <= p < q && 0 <= x < d.plans@[p].entry@.len() && about_state(
                    #[trigger] d.plans@[p].entry@[x],
                    false,
                ) ==> on_list(l@, p, x),
        decreases d.plans@.len() - q,
    {
        let mut x: usize = 0;
        while x < d.plans[q].entry.len()
            invariant
                q < d.plans@.len() && ws@.len() == d.plans@.len() && ws@[q as int] == words_of_plan(
                    *d,
                    q as int,
                ),
                x <= d.plans@[q as int].entry@.len(),
                forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
                forall|p: int, y: int|
                    0 <= p < q && 0 <= y < d.plans@[p].entry@.len() && about_state(
                        #[trigger] d.plans@[p].entry@[y],
                        false,
                    ) ==> on_list(l@, p, y),
                forall|y: int|
                    0 <= y < x && about_state(#[trigger] d.plans@[q as int].entry@[y], false)
                        ==> on_list(l@, q as int, y),
            decreases d.plans@[q as int].entry@.len() - x,
        {
            count(steps, 1);
            let a = &d.plans[q].entry[x];
            if about_state_x(a, false) {
                let units = match &ws[q] {
                    Some(t) => state_fact_x(a, t, None),
                    None => None,
                };
                let units = match units {
                    Some(c) => c,
                    None => return Err(refuse_state(CAUSE_STATE_READ, q, None, vec![x as i64])),
                };
                if !off_host_x(d, q, a, steps) {
                    return Err(refuse_state(CAUSE_STATE_HOST, q, None, vec![x as i64]));
                }
                let r = StateRead { plan: q, fact: x, units };
                proof {
                    lemma_listed_more(l@, r);
                    assert(read_ok(*d, r)) by {
                        reveal(read_ok);
                    }
                }
                l.push(r);
            }
            x += 1;
        }
        q += 1;
    }
    Ok(l)
}

/// The units of every read, each once.
fn units_of(l: &Vec<StateRead>) -> (cs: Vec<PagedCacheLayoutData>)
    requires
        forall|i: int| 0 <= i < l@.len() ==> (#[trigger] l@[i]).units.wf(),
    ensures
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
{
    let mut cs: Vec<PagedCacheLayoutData> = Vec::new();
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            forall|x: int| 0 <= x < l@.len() ==> (#[trigger] l@[x]).units.wf(),
            forall|x: int| 0 <= x < cs@.len() ==> (#[trigger] cs@[x]).wf(),
        decreases l@.len() - i,
    {
        let c = &l[i].units;
        if place_of(&cs, c).is_none() {
            cs.push(c.again());
        }
        i += 1;
    }
    cs
}

/// The words by which each state of `cs` goes in plan `p`. `None`: one of them goes by none.
fn words_of_states(
    d: &DeploymentData,
    cs: &Vec<PagedCacheLayoutData>,
    p: usize,
    t: &Option<StateWords>,
) -> (r: Option<Vec<Option<StateWords>>>)
    requires
        p < d.plans@.len() && *t == words_of_plan(*d, p as int),
    ensures
        r matches Some(ws) ==> ws@.len() == cs@.len() && forall|i: int|
            0 <= i < ws@.len() ==> state_goes_by(*d, p as int, #[trigger] ws@[i]),
{
    let l = copies_of_plan_x(d, p);
    let mut ws: Vec<Option<StateWords>> = Vec::new();
    while ws.len() < cs.len()
        invariant
            p < d.plans@.len() && *t == words_of_plan(*d, p as int) && l@ == copies_of_plan(
                *d,
                p as int,
            ),
            ws@.len() <= cs@.len() && forall|i: int|
                0 <= i < ws@.len() ==> state_goes_by(*d, p as int, #[trigger] ws@[i]),
        decreases cs@.len() - ws@.len(),
    {
        let w = find_state_words_at(d, p, t, &l, cs[ws.len()].layout.pool.0)?;
        ws.push(w);
    }
    Some(ws)
}

/// Where the units stand on the list.
fn place_of(cs: &Vec<PagedCacheLayoutData>, c: &PagedCacheLayoutData) -> (r: Option<usize>)
    ensures
        r matches Some(k) ==> k < cs@.len() && cs@[k as int].den() == c.den(),
{
    let mut k: usize = 0;
    while k < cs.len()
        decreases cs@.len() - k,
    {
        if cs[k].same(c) {
            return Some(k);
        }
        k += 1;
    }
    None
}

/// The parameters by which plan `p`, which restores states, says the unit of each state of `cs`,
/// with its writes held against them. `Err`: the event that writes elsewhere, or `None` where the
/// plan says no unit of a state, or more than one, or lacks its buffer.
fn numbers_of_states(
    d: &DeploymentData,
    cs: &Vec<PagedCacheLayoutData>,
    p: usize,
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<Vec<u64>, Option<EventAt>>)
    requires
        den_ok(*d, p as int) && p < d.plans@.len(),
        lists.are_of(d.plans@[p as int], d.contracts@),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
    ensures
        r matches Ok(ns) ==> ns@.len() == cs@.len() && forall|i: int|
            0 <= i < ns@.len() ==> by_number(*d, p as int, cs@[i].den().layout.pool.0)
                && stores_listed(
                d.den(),
                p as nat,
                (#[trigger] cs@[i]).den(),
                device_unit_cells(cs@[i].den(), ns@[i]),
            ),
{
    let mut ns: Vec<u64> = Vec::new();
    while ns.len() < cs.len()
        invariant
            den_ok(*d, p as int) && p < d.plans@.len(),
            lists.are_of(d.plans@[p as int], d.contracts@),
            forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
            ns@.len() <= cs@.len() && forall|i: int|
                0 <= i < ns@.len() ==> by_number(*d, p as int, cs@[i].den().layout.pool.0)
                    && stores_listed(
                    d.den(),
                    p as nat,
                    (#[trigger] cs@[i]).den(),
                    device_unit_cells(cs@[i].den(), ns@[i]),
                ),
        decreases cs@.len() - ns@.len(),
    {
        let c = &cs[ns.len()];
        assert(c.wf());
        let device_unit = match device_unit_param_x(d, p, c.layout.pool.0, steps) {
            Some(Some(device_unit)) => device_unit,
            _ => return Err(None),
        };
        check_plan_stores_in_device_unit(d, p, c, device_unit, lists, steps)?;
        ns.push(device_unit);
    }
    Ok(ns)
}

/// `says_unit`, decided, with the numbers.
fn find_said_unit(d: &DeploymentData, r: &StateRead, p: usize, steps: &mut u64) -> (k: Option<
    CopyAt,
>)
    requires
        p < d.plans@.len() && r.plan < d.plans@.len() && r.fact
            < d.plans@[r.plan as int].entry@.len() && r.units.wf(),
    ensures
        k matches Some(k) ==> says_unit(*d, p as int, r.of(*d), r.units.den(), k),
{
    let a = &d.plans[r.plan].entry[r.fact];
    let xs = &d.plans[p].exit;
    if !matches!(a, AssertData::Stores { .. }) {
        return None;
    }
    count(steps, xs.len() as u64);
    let mut n: Option<CopyAt> = None;
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            p < d.plans@.len() && a is Stores && *a == r.of(*d) && r.units.wf(),
            *xs == d.plans@[p as int].exit && y <= xs@.len(),
            n is Some ==> exists|i: int| #[trigger] about(*d, p as int, i, *a, r.units.den()),
            forall|i: int|
                0 <= i < y && #[trigger] about(*d, p as int, i, *a, r.units.den()) ==> n is Some
                    && device_state_form(xs@[i].den(), a.den(), r.units.den(), n->Some_0),
        decreases xs@.len() - y,
    {
        if check_exit_fact_about(a, &xs[y], r.units.layout.pool.0) {
            let k = find_device_state_params(&xs[y], a, &r.units)?;
            if let Some(m) = &n {
                if m.device_unit != k.device_unit || m.row != k.row || m.first != k.first {
                    return None;
                };
            }
            assert(about(*d, p as int, y as int, *a, r.units.den()));
            n = Some(k);
        }
        y += 1;
    }
    proof {
        reveal(says_unit);
    }
    n
}

/// **Plan `p`, which restores states, restores every state that is read.** A model's states are one
/// for each layer, and a request goes on from all of them or from none.
fn check_restore_plan(
    d: &DeploymentData,
    l: &Vec<StateRead>,
    cs: &Vec<PagedCacheLayoutData>,
    p: usize,
    steps: &mut u64,
) -> (r: Result<Option<CopyAt>, Refusal>)
    requires
        den_ok(*d, p as int) && words_of_plan(*d, p as int) is None,
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
        forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
    ensures
        r matches Ok(n) ==> forall|i: int|
            0 <= i < l@.len() ==> plan_keeps_state(*d, #[trigger] l@[i], p as int) && unit_said(
                *d,
                p as int,
                l@[i].of(*d),
                n,
            ),
{
    proof {
        reveal(den_ok);
    }
    let mut n: Option<CopyAt> = None;
    let Some(lists) = EventTiles::of_plan(&d.plans[p], &d.contracts, steps) else {
        return Err(refuse_state(CAUSE_STATE_WRITE, p, None, vec![]));
    };
    let ns = match numbers_of_states(d, cs, p, &lists, steps) {
        Ok(ns) => ns,
        Err(Some(at)) => return Err(
            refuse_state(CAUSE_STATE_WRITE, p, Some(at.0), vec![at.1 as i64]),
        ),
        Err(None) => return Err(refuse_state(CAUSE_STATE_WRITE, p, None, vec![])),
    };
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && p < d.plans@.len() && ns@.len() == cs@.len() && words_of_plan(
                *d,
                p as int,
            ) is None,
            forall|x: int| 0 <= x < l@.len() ==> read_ok(*d, #[trigger] l@[x]),
            forall|x: int|
                0 <= x < cs@.len() ==> by_number(*d, p as int, cs@[x].den().layout.pool.0)
                    && stores_listed(
                    d.den(),
                    p as nat,
                    (#[trigger] cs@[x]).den(),
                    device_unit_cells(cs@[x].den(), ns@[x]),
                ),
            forall|x: int|
                0 <= x < i ==> plan_keeps_state(*d, #[trigger] l@[x], p as int) && n is Some
                    && unit_said(*d, p as int, l@[x].of(*d), n),
        decreases l@.len() - i,
    {
        let r = &l[i];
        assert(read_ok(*d, l@[i as int]));
        proof {
            reveal(read_ok);
        }
        let k = match (place_of(cs, &r.units), find_said_unit(d, r, p, steps)) {
            (Some(x), Some(k)) if ns[x] == k.device_unit && check_same_buffers(
                d,
                r.plan,
                p,
                &d.plans[r.plan].entry[r.fact],
                steps,
            ) => k,
            _ => return Err(
                refuse_state(CAUSE_STATE_LEFT, p, None, vec![r.plan as i64, r.fact as i64]),
            ),
        };
        if let Some(m) = &n {
            if m.device_unit != k.device_unit || m.row != k.row || m.first != k.first {
                return Err(
                    refuse_state(CAUSE_STATE_PART, p, None, vec![r.plan as i64, r.fact as i64]),
                );
            };
        }
        n = Some(k);
        assert(unit_said(*d, p as int, r.of(*d), n)) by {
            lemma_read_buffer(*d, *r);
            reveal(unit_said);
            assert(says_unit(*d, p as int, r.of(*d), r.units.den(), k));
        }
        assert(plan_keeps_state(*d, l@[i as int], p as int)) by {
            assert(unit_restored(*d, r.plan as int, r.of(*d), r.units.den(), p as int, k)) by {
                reveal(unit_restored);
            }
            reveal(restores_state);
            reveal(plan_keeps_state);
        }
        i += 1;
    }
    if l.is_empty() {
        return Ok(None);
    }
    Ok(n)
}

/// Whether plan `p` has no tables and says by a number what it leaves in the buffer of the first
/// state: it copies states back.
fn is_state_restore(
    d: &DeploymentData,
    cs: &Vec<PagedCacheLayoutData>,
    p: usize,
    t: &Option<StateWords>,
    steps: &mut u64,
) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r ==> *t is None,
{
    t.is_none() && !cs.is_empty() && any_number_x(d, p, steps)
        && matches!(device_unit_param_x(d, p, cs[0].layout.pool.0, steps), Some(Some(_)))
}

/// Plan `p` keeps every state that is read.
fn check_plan(
    d: &DeploymentData,
    l: &Vec<StateRead>,
    cs: &Vec<PagedCacheLayoutData>,
    p: usize,
    t: &Option<StateWords>,
    steps: &mut u64,
) -> (r: Result<Option<CopyAt>, Refusal>)
    requires
        den_ok(*d, p as int) && *t == words_of_plan(*d, p as int),
        forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
    ensures
        r matches Ok(n) ==> forall|i: int|
            0 <= i < l@.len() ==> plan_keeps_state(*d, #[trigger] l@[i], p as int) && unit_said(
                *d,
                p as int,
                l@[i].of(*d),
                n,
            ),
{
    proof {
        reveal(den_ok);
    }
    if is_state_restore(d, cs, p, t, steps) {
        return check_restore_plan(d, l, cs, p, steps);
    }
    let ws = match words_of_states(d, cs, p, t) {
        Some(ws) => ws,
        None => return Err(refuse_state(CAUSE_STATE_LEFT, p, None, vec![])),
    };
    let Some(lists) = EventTiles::of_plan(&d.plans[p], &d.contracts, steps) else {
        return Err(refuse_state(CAUSE_STATE_WRITE, p, None, vec![]));
    };
    match check_plan_by_unit(d, p, cs, &ws, &lists, steps) {
        Ok(()) => {},
        Err(Some(at)) => return Err(
            refuse_state(CAUSE_STATE_WRITE, p, Some(at.0), vec![at.1 as i64]),
        ),
        Err(None) => return Err(refuse_state(CAUSE_STATE_WRITE, p, None, vec![])),
    }
    let w = match written_allocs(d, p, steps) {
        Some(w) => w,
        None => return Err(refuse_state(CAUSE_STATE_LEFT, p, None, vec![])),
    };
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && p < d.plans@.len() && ws@.len() == cs@.len(),
            marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
            forall|x: int| 0 <= x < l@.len() ==> read_ok(*d, #[trigger] l@[x]),
            forall|x: int|
                0 <= x < cs@.len() ==> plan_by_unit(
                    d.den(),
                    p as int,
                    (#[trigger] cs@[x]).den(),
                    writes_of_words(ws@[x]),
                ),
            forall|x: int| 0 <= x < ws@.len() ==> state_goes_by(*d, p as int, #[trigger] ws@[x]),
            forall|x: int|
                0 <= x < i ==> plan_keeps_state(*d, #[trigger] l@[x], p as int) && unit_said(
                    *d,
                    p as int,
                    l@[x].of(*d),
                    None,
                ),
        decreases l@.len() - i,
    {
        assert(read_ok(*d, l@[i as int]));
        let k = match place_of(cs, &l[i].units) {
            Some(k) => k,
            None => return Err(
                refuse_state(CAUSE_STATE_LEFT, p, None, vec![l[i].plan as i64, l[i].fact as i64]),
            ),
        };
        if !check_plan_keeps_state(d, &l[i], p, &ws[k], &w, steps) {
            return Err(
                refuse_state(CAUSE_STATE_LEFT, p, None, vec![l[i].plan as i64, l[i].fact as i64]),
            );
        }
        assert(unit_said(*d, p as int, l@[i as int].of(*d), None)) by {
            lemma_said_by_words(*d, l@[i as int], p as int, ws@[k as int]);
        }
        assert(plan_keeps_state(*d, l@[i as int], p as int)) by {
            assert(plan_by_unit(
                d.den(),
                p as int,
                cs@[k as int].den(),
                writes_of_words(ws@[k as int]),
            ));
            assert(keeps_by(*d, l@[i as int], p as int, ws@[k as int])) by {
                reveal(keeps_by);
            }
            reveal(plan_keeps_state);
        }
        i += 1;
    }
    Ok(None)
}

/// What a plan says of the state's buffer by its words, it says by no number.
proof fn lemma_said_by_words(d: DeploymentData, r: StateRead, p: int, w: Option<StateWords>)
    requires
        read_ok(d, r) && exists|es: Seq<UnitFact>| #[trigger] keeps_with(d, r, p, w, es),
    ensures
        unit_said(d, p, r.of(d), None),
{
    lemma_read_buffer(d, r);
    let es = choose|es: Seq<UnitFact>| #[trigger] keeps_with(d, r, p, w, es);
    reveal(keeps_with);
    reveal(unit_said);
}

/// The state that `r` reads lies in the buffer of its units.
proof fn lemma_read_buffer(d: DeploymentData, r: StateRead)
    requires
        read_ok(d, r),
    ensures
        r.units.den().layout.pool.0 == units_in(r.of(d)),
{
    reveal(read_ok);
    reveal(unit_box);
    reveal(unit_cell);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let cs = r.of(d)->Stores_view.cells@;
    assert(r.of(d).den()->Stores_view.cells[0] == cs[0].den());
}

/// What all plans keep is kept.
proof fn lemma_state_kept(d: DeploymentData, r: StateRead) -> (f: UnitFacts)
    requires
        read_ok(d, r),
        forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] plan_keeps_state(d, r, p),
    ensures
        state_kept(d, r.plan as int, r.of(d), f, plan_words(d), plan_copies(d)) && f.entry.c
            == r.units.den(),
{
    reveal(read_ok);
    let (q, ts, cs, n) = (r.plan as int, plan_words(d), plan_copies(d), d.plans@.len());
    let by = |p: int| choose|w: Option<StateWords>| #[trigger] keeps_by(d, r, p, w);
    let f = UnitFacts {
        entry: state_fact(r.of(d).den(), r.units, words_of_plan(d, q)->Some_0, None),
        exits: |p: int|
            if restores_state(d, r, p) {
                Seq::empty()
            } else {
                choose|es: Seq<UnitFact>| #[trigger] keeps_with(d, r, p, by(p), es)
            },
        writes: Seq::new(
            n,
            |p: int|
                if restores_state(d, r, p) {
                    None
                } else {
                    writes_of_words(by(p))
                },
        ),
        restores: |p: int|
            if restores_state(d, r, p) {
                Some(choose|k: CopyAt| #[trigger] unit_restored(d, q, r.of(d), r.units.den(), p, k))
            } else {
                None
            },
    };
    assert forall|p: int| 0 <= p < n && restores_state(d, r, p) implies #[trigger] unit_part(
        d,
        q,
        r.of(d),
        f,
        p,
    ) && plan_by_tables(f, p, ts, cs) by {
        reveal(restores_state);
        reveal(unit_part);
        reveal(plan_by_tables);
    }
    assert forall|p: int| 0 <= p < n && !restores_state(d, r, p) implies #[trigger] unit_part(
        d,
        q,
        r.of(d),
        f,
        p,
    ) && plan_by_tables(f, p, ts, cs) by {
        assert(plan_keeps_state(d, r, p));
        reveal(plan_keeps_state);
        reveal(unit_part);
        let w = by(p);
        assert(keeps_by(d, r, p, w));
        reveal(keeps_by);
        assert(keeps_with(d, r, p, w, (f.exits)(p)));
        reveal(keeps_with);
        reveal(plan_keeps_unit);
        reveal(state_goes_by);
        reveal(plan_by_tables);
        reveal(plan_by_copy);
        reveal(exits_by_tables);
        if let Some(t) = words_of_plan(d, p) {
            let c = choose|c: int|
                0 <= c < copies_of_plan(d, p).len() && w == Some(
                    by_copy(t, #[trigger] copies_of_plan(d, p)[c]),
                );
            assert(plan_by_copy(f, p, by_copy(t, cs(p)[c])));
        }
    }
    assert(unit_kept(d, q, r.of(d), f)) by {
        reveal(unit_kept);
    }
    assert forall|p: int| 0 <= p < n implies #[trigger] plan_by_tables(f, p, ts, cs) by {
        assert(unit_part(d, q, r.of(d), f, p));
    }
    reveal(state_kept);
    f
}

/// Every plan keeps the state that `r` reads, in the units that `r` says.
#[verifier::opaque]
pub(crate) open spec fn read_kept(d: DeploymentData, r: StateRead) -> bool {
    &&& r.plan < d.plans@.len() && r.fact < d.plans@[r.plan as int].entry@.len() && r.units.wf()
        && off_host(d, r.plan as int, r.of(d))
    &&& exists|f: UnitFacts| #[trigger]
        state_kept(d, r.plan as int, r.of(d), f, plan_words(d), plan_copies(d)) && f.entry.c
            == r.units.den()
}

/// Plan `p` says of each state on the list what `n` says.
// verus-lint: allow(no-new-open-spec): one predicate over a list, for a choice by name
pub(crate) open spec fn all_said(
    d: DeploymentData,
    l: Seq<StateRead>,
    p: int,
    n: Option<CopyAt>,
) -> bool {
    forall|i: int| 0 <= i < l.len() ==> unit_said(d, p, (#[trigger] l[i]).of(d), n)
}

/// It says one thing of them all.
#[verifier::opaque]
pub(crate) open spec fn reads_said(d: DeploymentData, l: Seq<StateRead>, p: int) -> bool {
    exists|n: Option<CopyAt>| #[trigger] all_said(d, l, p, n)
}

/// The words of every plan, and every entry fact about a state.
pub(crate) type StatesRead = (Vec<Option<StateWords>>, Vec<StateRead>);

/// **Every state that an entry fact reads, kept by every plan**, or the refusal of the first that
/// is not. The words of each plan are read once, then each state once, then each plan is held
/// against all of them.
pub(crate) fn states_read(d: &DeploymentData, steps: &mut u64) -> (r: Result<StatesRead, Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r matches Ok(x) ==> {
            &&& x.0@.len() == d.plans@.len() && forall|p: int|
                0 <= p < x.0@.len() ==> #[trigger] x.0@[p] == words_of_plan(*d, p)
            &&& forall|i: int| 0 <= i < x.1@.len() ==> read_kept(*d, #[trigger] x.1@[i])
            &&& forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] reads_said(*d, x.1@, p)
            &&& forall|q: int, y: int|
                0 <= q < d.plans@.len() && 0 <= y < d.plans@[q].entry@.len() && about_state(
                    #[trigger] d.plans@[q].entry@[y],
                    false,
                ) ==> on_list(x.1@, q, y)
        },
{
    let mut ws: Vec<Option<StateWords>> = Vec::new();
    while ws.len() < d.plans.len()
        invariant
            ws@.len() <= d.plans@.len(),
            forall|p: int| 0 <= p < ws@.len() ==> #[trigger] ws@[p] == words_of_plan(*d, p),
        decreases d.plans@.len() - ws@.len(),
    {
        let t = words_of_plan_x(d, ws.len());
        ws.push(t);
    }
    let l = state_reads(d, &ws, steps)?;
    // A model without a state costs one look at its entry facts.
    if l.is_empty() {
        proof {
            reveal(reads_said);
            assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] reads_said(
                *d,
                l@,
                p,
            ) by {
                assert(all_said(*d, l@, p, None));
            }
        }
        return Ok((ws, l));
    }
    proof {
        assert forall|i: int| 0 <= i < l@.len() implies (#[trigger] l@[i]).units.wf() by {
            assert(read_ok(*d, l@[i]));
            reveal(read_ok);
        }
    }
    let cs = units_of(&l);
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            input_bounds_ok(*d),
            p <= d.plans@.len() && ws@.len() == d.plans@.len(),
            forall|x: int| 0 <= x < ws@.len() ==> #[trigger] ws@[x] == words_of_plan(*d, x),
            forall|i: int| 0 <= i < l@.len() ==> read_ok(*d, #[trigger] l@[i]),
            forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
            forall|i: int, x: int|
                0 <= i < l@.len() && 0 <= x < p ==> #[trigger] plan_keeps_state(*d, l@[i], x),
            forall|x: int| 0 <= x < p ==> #[trigger] reads_said(*d, l@, x),
        decreases d.plans@.len() - p,
    {
        proof {
            assert forall|u: int| 0 <= u < d.plans@[p as int].units@.len() implies (
            #[trigger] d.plans@[p as int].units@[u]).contract.0 < d.contracts@.len() by {
                lemma_bounds_unit(*d, p as int, u);
            }
            reveal(den_ok);
        }
        let n = check_plan(d, &l, &cs, p, &ws[p], steps)?;
        assert(reads_said(*d, l@, p as int)) by {
            reveal(reads_said);
            assert(all_said(*d, l@, p as int, n));
        }
        p += 1;
    }
    proof {
        assert forall|i: int| 0 <= i < l@.len() implies read_kept(*d, #[trigger] l@[i]) by {
            assert(read_ok(*d, l@[i]));
            let f = lemma_state_kept(*d, l@[i]);
            reveal(read_ok);
            reveal(read_kept);
        }
    }
    Ok((ws, l))
}

/// **`states_kept`, decided** (`states_read`).
pub fn check_states(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> states_kept(*d),
{
    let x = states_read(d, steps)?;
    proof {
        lemma_reads_kept(*d, x.1@);
    }
    Ok(())
}

/// The list that `states_read` gives has every state that an entry fact reads.
proof fn lemma_reads_kept(d: DeploymentData, l: Seq<StateRead>)
    requires
        forall|i: int| 0 <= i < l.len() ==> read_kept(d, #[trigger] l[i]),
        forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] reads_said(d, l, p),
        forall|q: int, y: int|
            0 <= q < d.plans@.len() && 0 <= y < d.plans@[q].entry@.len() && about_state(
                #[trigger] d.plans@[q].entry@[y],
                false,
            ) ==> on_list(l, q, y),
    ensures
        states_kept(d),
{
    assert forall|q: int, y: int|
        0 <= q < d.plans@.len() && 0 <= y < d.plans@[q].entry@.len() && about_state(
            #[trigger] d.plans@[q].entry@[y],
            false,
        ) implies off_host(d, q, d.plans@[q].entry@[y]) && exists|f: UnitFacts| #[trigger]
        state_kept(d, q, d.plans@[q].entry@[y], f, plan_words(d), plan_copies(d)) by {
        let i = lemma_on_list(l, q, y);
        assert(read_kept(d, l[i]));
        reveal(read_kept);
    }
    assert(states_together(d)) by {
        assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] says_one_unit(d, p) by {
            reveal(says_one_unit);
            assert(reads_said(d, l, p));
            reveal(reads_said);
            let n = choose|n: Option<CopyAt>| #[trigger] all_said(d, l, p, n);
            assert(states_said(d, p, n)) by {
                reveal(states_said);
                assert forall|q: int, x: int|
                    0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && about_state(
                        #[trigger] d.plans@[q].entry@[x],
                        false,
                    ) implies unit_said(d, p, d.plans@[q].entry@[x], n) by {
                    let i = lemma_on_list(l, q, x);
                    assert(unit_said(d, p, l[i].of(d), n));
                }
            }
        }
        reveal(states_together);
    }
    reveal(states_kept);
}

/// **[`check_states`], and every state that a copy reads by its record's numbers is one of those**
/// (`check_state_copies`). The states are read once.
pub fn check_states_and_copies(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> states_kept(*d) && state_copies_followed(*d),
{
    let x = states_read(d, steps)?;
    proof {
        lemma_reads_kept(*d, x.1@);
    }
    check_state_copies(d, &x.1, steps)
}

/// Where the list has it.
pub(crate) proof fn lemma_on_list(l: Seq<StateRead>, q: int, x: int) -> (i: int)
    requires
        on_list(l, q, x),
    ensures
        0 <= i < l.len() && l[i].plan == q && l[i].fact == x,
{
    reveal(on_list);
    choose|i: int| 0 <= i < l.len() && (#[trigger] l[i]).plan == q && l[i].fact == x
}

// ---------------------------------------------------------------- The kind
/// A recurrent or a convolution state, each in a unit of its own: the state after a step of a
/// request.
pub struct KeptStates;

impl Named for KeptStates {
    open spec fn id() -> Seq<char> {
        "coral/states"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/states"
    }
}

impl StoreSpec for KeptStates {
    /// A step reads the state before it by its row's word, a copy one by its record's number.
    open spec fn is_about(a: AssertData) -> bool {
        about_state(a, false) || state_by_params(a)
    }

    /// The state after a step that a batched request runs.
    open spec fn is_left(a: AssertData) -> bool {
        about_state(a, true)
    }

    open spec fn kept_by_plans(d: DeploymentData, n: KeyParts) -> bool {
        states_kept(d) && state_copies_followed(d)
    }

    fn check_is_about(a: &AssertData, steps: &mut u64) -> (r: bool) {
        about_state_x(a, false) || state_by_params_x(a)
    }

    fn check_is_left(a: &AssertData, steps: &mut u64) -> (r: bool) {
        about_state_x(a, true)
    }

    fn check(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        check_states_and_copies(d, steps)
    }
}

} // verus!
