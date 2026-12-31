//! **Offload**: a piece of a prefix is copied to the host cache (`EngineHandle::choose_offload`),
//! and pages are evicted from the GPU when a request needs room, those with a copy in the host
//! cache first (`EngineHandle::make_device_room`).
use super::super::tiered_marks::HostPlaceEvent;
use super::super::transfer_requests::{OutCopies, Piece};
#[cfg(verus_keep_ghost)]
use super::super::calls::run::all_of;
#[cfg(verus_keep_ghost)]
use super::super::super::full::{self, others_same};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::host_transfers::{
    has_move, lemma_that_move, newly_filled,
};
use coral_runtime_table_checks::request_cells::RequestSlotPages;
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_remainder_lower,
    mul::{lemma_mul_inequality, lemma_mul_is_commutative},
};

verus! {

/// The index of the move of place `device_place` of kind `kind` on the GPU.
fn move_of(moves: &[KeptMove], kind: usize, device_place: u32, first: usize) -> (i: usize)
    requires
        has_move(moves@, kind as int, device_place),
    ensures
        i < moves@.len() && moves@[i as int].kind == kind && moves@[i as int].device_place
            == device_place,
{
    // The pools name the pages in the order of the piece, so it is usually at index `first`.
    // Otherwise all moves are searched.
    if first < moves.len() && moves[first].kind == kind && moves[first].device_place
        == device_place {
        return first;
    }
    let mut i: usize = 0;
    while i < moves.len()
        invariant
            i <= moves@.len() && has_move(moves@, kind as int, device_place),
            forall|j: int|
                0 <= j < i ==> !((#[trigger] moves@[j]).kind == kind && moves@[j].device_place
                    == device_place),
        decreases moves@.len() - i,
    {
        if moves[i].kind == kind && moves[i].device_place == device_place {
            return i;
        }
        i += 1;
    }
    proof {
        let j = lemma_that_move(moves@, kind as int, device_place);
        assert(false);
    }
    0
}

/// The move that takes the piece's state, if one does. If the piece has no state, none is searched
/// for: the kind of a state is the number after the last store's, which can also be that of a
/// windowed store.
fn find_state_move(p: &Piece, moves: &[KeptMove]) -> (m: Option<KeptMove>)
    ensures
        m matches Some(m) ==> p.recurrent_state is Some && m.kind == STATE && moves@.contains(m),
{
    let _state = p.recurrent_state?;
    let mut i: usize = moves.len();
    while i > 0
        invariant
            i <= moves@.len() && p.recurrent_state is Some,
        decreases i,
    {
        i -= 1;
        if moves[i].kind == STATE {
            assert(moves@[i as int] == moves[i as int]);
            return Some(moves[i]);
        }
    }
    None
}

/// Mark `x` of the piece gets the place in the host cache to which its own page is copied.
spec fn paired(
    p: Piece,
    moves: Seq<KeptMove>,
    marks: Seq<(MarkId, HostCachePlaces)>,
    x: int,
) -> bool {
    marks[x].0 == p.marks@[x] && exists|j: int|
        0 <= j < moves.len() && (#[trigger] moves[j]).kind == PAGE && moves[j].device_place
            == p.device_pages@[x] && moves[j].host_place == marks[x].1.page
}

/// The windowed pages of the piece, by their numbers in their store.
fn window_pages(p: &Piece) -> (l: Vec<u32>)
    ensures
        l@.len() == p.windows@.len() && forall|j: int|
            0 <= j < l@.len() ==> #[trigger] l@[j] == p.windows@[j].1,
{
    let mut l: Vec<u32> = Vec::with_capacity(p.windows.len());
    let mut j: usize = 0;
    while j < p.windows.len()
        invariant
            j <= p.windows@.len() && l@.len() == j && forall|k: int|
                0 <= k < j ==> #[trigger] l@[k] == p.windows@[k].1,
        decreases p.windows@.len() - j,
    {
        l.push(p.windows[j].1);
        j += 1;
    }
    l
}

/// The piece has no windowed page twice, and a piece with one has no state.
spec fn windows_alone(p: Piece) -> bool {
    &&& forall|j: int, l: int|
        0 <= j < l < p.windows@.len() ==> (#[trigger] p.windows@[j]).1 != (
        #[trigger] p.windows@[l]).1
    &&& p.recurrent_state is Some ==> p.windows@.len() == 0
}

/// **The places of the marks once this copy is over**, by what the pools say of its moves: each
/// mark gets the place of its own page. No token depends on this. What a place holds is known from
/// the record that filled it (`HostCache::fills`), and a restore is not submitted if its step is
/// not the mark's. A wrong pair would cost a request its place. `was`, `now`: the places in the
/// host cache before the copy was submitted, and after.
fn marks_of(
    p: &Piece,
    moves: &[KeptMove],
    Ghost(was): Ghost<HostCachePools>,
    Ghost(now): Ghost<HostCachePools>,
) -> (marks: Vec<(MarkId, HostCachePlaces)>)
    requires
        p.is_well_formed() && now.kinds().len() == was.kinds().len() && forall|k: int|
            0 <= k < was.kinds().len() ==> (#[trigger] now.kinds()[k]).pages()
                == was.kinds()[k].pages(),
        forall|j: int| 0 <= j < moves@.len() ==> newly_filled(was, now, #[trigger] moves@[j]),
        forall|i: int, j: int|
            0 <= i < j < moves@.len() ==> (#[trigger] moves@[i]).kind != (#[trigger] moves@[j]).kind
                || moves@[i].host_place != moves@[j].host_place,
        forall|i: int|
            0 <= i < p.device_pages@.len() ==> has_move(
                moves@,
                PAGE as int,
                #[trigger] p.device_pages@[i],
            ),
        windows_alone(*p) && forall|j: int|
            0 <= j < p.windows@.len() ==> has_move(
                moves@,
                WINDOW as int,
                (#[trigger] p.windows@[j]).1,
            ),
    ensures
        are_filled(now, marks@, 0) && marks@.len() == p.marks@.len(),
        forall|x: int| 0 <= x < marks@.len() ==> #[trigger] paired(*p, moves@, marks@, x),
{
    #[allow(clippy::manual_map, reason = "Verus reads a plain match")]
    let recurrent_state = match find_state_move(p, moves) {
        Some(m) => Some(m.host_place),
        None => None,
    };
    let mut marks: Vec<(MarkId, HostCachePlaces)> = Vec::with_capacity(p.marks.len());
    let ghost mut at: Seq<int> = Seq::empty();
    // How many of the windowed pages have their place so far. `to`: for each mark that has one,
    // which of these pages it is and which move takes it.
    let mut next: usize = 0;
    let ghost mut to: Seq<(int, int)> = Seq::empty();
    let mut i: usize = 0;
    while i < p.marks.len()
        invariant
            i <= p.marks@.len() == p.device_pages@.len() && marks@.len() == i && at.len() == i
                && p.device_pages@.no_duplicates(),
            now.kinds().len() == was.kinds().len() && forall|k: int|
                0 <= k < was.kinds().len() ==> (#[trigger] now.kinds()[k]).pages()
                    == was.kinds()[k].pages(),
            forall|j: int| 0 <= j < moves@.len() ==> newly_filled(was, now, #[trigger] moves@[j]),
            forall|i: int, j: int|
                0 <= i < j < moves@.len() ==> (#[trigger] moves@[i]).kind != (
                #[trigger] moves@[j]).kind || moves@[i].host_place != moves@[j].host_place,
            forall|i: int|
                0 <= i < p.device_pages@.len() ==> has_move(
                    moves@,
                    PAGE as int,
                    #[trigger] p.device_pages@[i],
                ),
            recurrent_state matches Some(s) ==> is_filled(now, STATE, s),
            forall|x: int| 0 <= x < i ==> (#[trigger] marks@[x]).0 == p.marks@[x],
            forall|x: int|
                0 <= x < i ==> 0 <= #[trigger] at[x] < moves@.len() && moves@[at[x]].kind == PAGE
                    && moves@[at[x]].device_place == p.device_pages@[x] && moves@[at[x]].host_place
                    == marks@[x].1.page,
            forall|x: int|
                0 <= x < i ==> ((#[trigger] marks@[x]).1.recurrent_state is Some ==> x
                    == p.state_after && marks@[x].1.recurrent_state == recurrent_state),
            windows_alone(*p) && forall|j: int|
                0 <= j < p.windows@.len() ==> has_move(
                    moves@,
                    WINDOW as int,
                    (#[trigger] p.windows@[j]).1,
                ),
            recurrent_state is Some ==> p.recurrent_state is Some,
            next <= p.windows@.len() && to.len() == i,
            forall|x: int|
                0 <= x < i && (#[trigger] marks@[x]).1.window is Some ==> {
                    &&& 0 <= (#[trigger] to[x]).0 < next && 0 <= to[x].1 < moves@.len()
                    &&& moves@[to[x].1].kind == WINDOW && moves@[to[x].1].device_place
                        == p.windows@[to[x].0].1 && moves@[to[x].1].host_place
                        == marks@[x].1.window->0
                },
            forall|x: int, y: int|
                0 <= x < y < i && (#[trigger] marks@[x]).1.window is Some && (
                #[trigger] marks@[y]).1.window is Some ==> to[x].0 < to[y].0,
        decreases p.marks@.len() - i,
    {
        let m = move_of(moves, PAGE, p.device_pages[i], i);
        // The windowed pages are in the order of their marks, and their moves come after those of
        // the first store.
        let mut window: Option<u32> = None;
        let ghost mut which: (int, int) = (0, 0);
        if next < p.windows.len() && p.windows[next].0 == i {
            assert(has_move(moves@, WINDOW as int, p.windows@[next as int].1));
            let w = move_of(
                moves,
                WINDOW,
                p.windows[next].1,
                p.device_pages.len().saturating_add(next),
            );
            window = Some(moves[w].host_place);
            proof {
                which = (next as int, w as int);
            }
            next += 1;
        }
        marks.push(
            (
                p.marks[i],
                HostCachePlaces {
                    page: moves[m].host_place,
                    recurrent_state: if i == p.state_after {
                        recurrent_state
                    } else {
                        None
                    },
                    window,
                },
            ),
        );
        proof {
            at = at.push(m as int);
            to = to.push(which);
        }
        i += 1;
    }
    proof {
        reveal(are_filled);
        assert forall|x: int| 0 <= x < marks@.len() implies #[trigger] paired(
            *p,
            moves@,
            marks@,
            x,
        ) by {
            assert(moves@[at[x]].kind == PAGE);
        }
        assert forall|x: int| 0 <= x < marks@.len() implies is_filled(
            now,
            PAGE,
            (#[trigger] marks@[x]).1.page,
        ) by {
            assert(newly_filled(was, now, moves@[at[x]]));
        }
        assert forall|x: int, y: int| 0 <= x < y < marks@.len() implies (
        #[trigger] marks@[x]).1.page != (#[trigger] marks@[y]).1.page by {
            let (a, b) = (at[x], at[y]);
            assert(p.device_pages@[x] != p.device_pages@[y]);
            if a < b {
                assert(moves@[a].kind != moves@[b].kind || moves@[a].host_place
                    != moves@[b].host_place);
            } else {
                assert(moves@[b].kind != moves@[a].kind || moves@[b].host_place
                    != moves@[a].host_place);
            }
        }
        assert forall|x: int|
            0 <= x < marks@.len() && (#[trigger] marks@[x]).1.window is Some implies is_filled(
            now,
            WINDOW,
            marks@[x].1.window->0,
        ) by {
            assert(newly_filled(was, now, moves@[to[x].1]));
        }
        assert forall|x: int, y: int|
            0 <= x < y < marks@.len() && (#[trigger] marks@[x]).1.window is Some && (
            #[trigger] marks@[y]).1.window is Some implies marks@[x].1.window
            != marks@[y].1.window by {
            let ((j, a), (l, b)) = (to[x], to[y]);
            assert(p.windows@[j].1 != p.windows@[l].1);
            if a < b {
                assert(moves@[a].kind != moves@[b].kind || moves@[a].host_place
                    != moves@[b].host_place);
            } else {
                assert(moves@[b].kind != moves@[a].kind || moves@[b].host_place
                    != moves@[a].host_place);
            }
        }
    }
    marks
}

/// **Keeps only the first `n` marks of the piece**, each with its page and its windowed page. The
/// state is not changed.
fn cut_to(p: &mut Piece, n: usize)
    requires
        old(p).is_well_formed() && 0 < n <= old(p).marks@.len(),
    ensures
        final(p).is_well_formed() && final(p).recurrent_state == old(p).recurrent_state
            && final(p).state_after == old(p).state_after && final(p).marks@ == old(p).marks@.take(
            n as int,
        ) && final(p).device_pages@ == old(p).device_pages@.take(n as int),
        final(p).windows@.len() <= old(p).windows@.len() && final(p).windows@ == old(
            p,
        ).windows@.take(final(p).windows@.len() as int),
{
    let ghost had = *p;
    p.marks.truncate(n);
    p.device_pages.truncate(n);
    while !p.windows.is_empty() && p.windows[p.windows.len() - 1].0 >= n
        invariant
            p.marks@ == had.marks@.take(n as int) && p.device_pages@ == had.device_pages@.take(
                n as int,
            ) && p.recurrent_state == had.recurrent_state && p.state_after == had.state_after
                && had.is_well_formed() && 0 < n <= had.marks@.len(),
            p.windows@.len() <= had.windows@.len() && p.windows@ == had.windows@.take(
                p.windows@.len() as int,
            ),
        decreases p.windows@.len(),
    {
        p.windows.pop();
        assert(p.windows@ =~= had.windows@.take(p.windows@.len() as int));
    }
    proof {
        // The last one that is left belongs to a mark before the `n`th, and they are in the order
        // of the marks.
        let last = p.windows@.len() - 1;
        assert forall|j: int| 0 <= j <= last implies (#[trigger] p.windows@[j]).0 < n
            && p.windows@[j] == had.windows@[j] by {
            assert(p.windows@[last] == had.windows@[last]);
            if j < last {
                assert(had.windows@[j].0 < had.windows@[last].0);
            }
        }
    }
}

/// What was said of the first `n` marks of the piece holds for the cut piece.
proof fn lemma_cut_is_of(
    w: RequestTextPages,
    x: RequestSlotPages,
    had: Piece,
    p: Piece,
    n: int,
    place: int,
)
    requires
        all_of(w, x, had, n, place) && p.is_well_formed() && 0 < n <= had.marks@.len()
            && had.is_well_formed() && p.marks@ == had.marks@.take(n) && p.device_pages@
            == had.device_pages@.take(n),
        p.windows@.len() <= had.windows@.len() && p.windows@ == had.windows@.take(
            p.windows@.len() as int,
        ),
    ensures
        all_of(w, x, p, n, place),
{
    assert forall|i: int| 0 <= i < n implies w.page_at(
        x,
        0,
        place - i,
        p.device_pages@[i],
        (#[trigger] p.marks@[i]).step,
    ) by {
        assert(p.marks@[i] == had.marks@[i] && p.device_pages@[i] == had.device_pages@[i]);
    }
    assert forall|j: int|
        0 <= j < p.windows@.len() && (#[trigger] p.windows@[j]).0 < n implies w.page_at(
        x,
        WINDOW as int,
        place - p.windows@[j].0,
        p.windows@[j].1,
        p.marks@[p.windows@[j].0 as int].step,
    ) by {
        assert(p.windows@[j] == had.windows@[j] && p.marks@[p.windows@[j].0 as int]
            == had.marks@[p.windows@[j].0 as int]);
    }
    assert forall|j: int, l: int| 0 <= j < l < p.windows@.len() implies (#[trigger] p.windows@[j]).1
        != (#[trigger] p.windows@[l]).1 by {
        assert(p.windows@[j] == had.windows@[j] && p.windows@[l] == had.windows@[l]);
    }
}

/// What the request slot's pages say of every move holds for the chosen one.
proof fn lemma_one_move_is_out(
    y: RequestSlotPages,
    host_pools: (HostCachePools, HostCachePools, int),
    recurrent_state: Option<u64>,
    moves: Seq<KeptMove>,
    m: KeptMove,
)
    requires
        moves.contains(m) && forall|j: int|
            0 <= j < moves.len() ==> y.is_out(
                host_pools.0,
                host_pools.1,
                host_pools.2,
                recurrent_state,
                #[trigger] moves[j],
            ),
    ensures
        y.is_out(host_pools.0, host_pools.1, host_pools.2, recurrent_state, m),
{
    let j = choose|j: int| 0 <= j < moves.len() && moves[j] == m;
    assert(y.is_out(host_pools.0, host_pools.1, host_pools.2, recurrent_state, moves[j]));
}

/// **Page `u` of store `k` may be read by copy `copy`**: no record in flight writes it, and the
/// mover holds it until the end of the copy is reported.
spec fn held_out(y: RequestSlotPages, copy: u64, k: int, u: u32) -> bool {
    y.settled(k, u as int) && y.copy_holds().contains(
        CopyHold { copy, store: k, page: u, alone: false },
    )
}

/// **The list of what is offloaded**, for the code that sends it. Page `i` of the piece is `i`
/// pages before the token sequence's last one, and the state is the one after the page at
/// `state_after`. `of`: how many pages precede the last one, how many steps a page has, and to
/// which token sequence they belong. `at`: the run, the request slots' pages before and after the
/// mover took them, and the copy. `host_pools`: the places in the host cache at both times, and the
/// mover's request slot.
fn build_offload_list(
    p: &Piece,
    of: (usize, usize, Ghost<RequestTextPages>),
    list: (&[(MarkId, HostCachePlaces)], &[KeptMove]),
    Ghost(at): Ghost<(Lineage, RequestSlotPages, RequestSlotPages, u64)>,
    Ghost(host_pools): Ghost<(HostCachePools, HostCachePools, int)>,
) -> (g: OffloadList)
    requires
        p.is_well_formed() && list.0@.len() == p.marks@.len() && 0 < p.device_pages@.len() <= of.0
            + 1 && of.2@.chain.len() == (of.0 + 1) * of.1 && (of.0 + 1) * of.1 <= u32::MAX,
        // The kind of a state is the number after the last store's.
        (p.recurrent_state is Some ==> at.1.stores().count() == STATE) && of.1 == at.1.sizes()[0]
            && of.2@.right(at.0, at.1) && at.2.log() == at.1.log() && at.2.same_sizes(at.1),
        all_of(of.2@, at.1, *p, p.marks@.len() as int, of.0 as int),
        p.recurrent_state matches Some(s) ==> p.state_after < p.marks@.len() && s
            == p.marks@[p.state_after as int].step,
        forall|j: int|
            0 <= j < list.1@.len() ==> at.2.is_out(
                host_pools.0,
                host_pools.1,
                host_pools.2,
                p.recurrent_state,
                #[trigger] list.1@[j],
            ),
        forall|i: int|
            0 <= i < p.device_pages@.len() ==> held_out(
                at.2,
                at.3,
                0,
                #[trigger] p.device_pages@[i],
            ),
        forall|j: int|
            0 <= j < p.windows@.len() ==> held_out(
                at.2,
                at.3,
                WINDOW as int,
                (#[trigger] p.windows@[j]).1,
            ),
    ensures
        offload_list_valid(at.0, at.2, g),
        forall|i: int|
            0 <= i < g.pages@.len() ==> held_out(
                at.2,
                at.3,
                (#[trigger] g.pages@[i]).kind as int,
                g.pages@[i].device_place,
            ),
        // Its state is in the unit that the mover reads.
        g.recurrent_state matches Some(s) ==> p.recurrent_state is Some && (
        at.2.stores().units() matches Some(u) && s.device_place == u.next_unit_words(
            host_pools.2,
        ).read_unit),
{
    let (place, size, whose) = of;
    let (marks, moves) = list;
    let ghost copy = at.3;
    proof {
        whose@.lemma_stays(at.0, at.1, at.2);
        assert(whose@.page_at(at.1, 0, place - 0, p.device_pages@[0], p.marks@[0].step));
        whose@.lemma_has_steps(at.0, at.1, 0, place as int);
        lemma_mul_inequality(1, place + 1, size as int);
        // A page has at least one step, so a token sequence has at most as many pages as steps.
        lemma_mul_inequality(1, size as int, place + 1);
        lemma_mul_is_commutative(size as int, place + 1);
    }
    let mut pages: Vec<OffloadItem> = Vec::with_capacity(p.marks.len());
    let mut i: usize = 0;
    while i < p.marks.len()
        invariant
            i <= p.marks@.len() == p.device_pages@.len() && marks@.len() == p.marks@.len()
                && p.marks@.len() <= place + 1 <= u32::MAX && pages@.len() == i,
            forall|i: int|
                0 <= i < p.marks@.len() ==> whose@.page_at(
                    at.2,
                    0,
                    place - i,
                    p.device_pages@[i],
                    (#[trigger] p.marks@[i]).step,
                ),
            forall|k: int|
                0 <= k < i ==> whose@.page_at(
                    at.2,
                    (#[trigger] pages@[k]).kind as int,
                    pages@[k].text_position as int,
                    pages@[k].device_place,
                    pages@[k].step,
                ),
            forall|i: int|
                0 <= i < p.device_pages@.len() ==> held_out(
                    at.2,
                    copy,
                    0,
                    #[trigger] p.device_pages@[i],
                ),
            forall|k: int|
                0 <= k < i ==> held_out(
                    at.2,
                    copy,
                    (#[trigger] pages@[k]).kind as int,
                    pages@[k].device_place,
                ),
        decreases p.marks@.len() - i,
    {
        assert(whose@.page_at(
            at.2,
            0,
            place - i,
            p.device_pages@[i as int],
            p.marks@[i as int].step,
        ));
        pages.push(
            OffloadItem {
                kind: PAGE,
                text_position: (place - i) as u32,
                device_place: p.device_pages[i],
                host_place: marks[i].1.page,
                step: p.marks[i].step,
            },
        );
        i += 1;
    }
    // After them come the pages of the windowed store, each for the same page of the token
    // sequence.
    let mut j: usize = 0;
    while j < p.windows.len()
        invariant
            j <= p.windows@.len() && p.is_well_formed() && marks@.len() == p.marks@.len()
                && p.marks@.len() <= place + 1 <= u32::MAX,
            forall|j: int|
                0 <= j < p.windows@.len() ==> whose@.page_at(
                    at.2,
                    WINDOW as int,
                    place - (#[trigger] p.windows@[j]).0,
                    p.windows@[j].1,
                    p.marks@[p.windows@[j].0 as int].step,
                ),
            forall|k: int|
                0 <= k < pages@.len() ==> whose@.page_at(
                    at.2,
                    (#[trigger] pages@[k]).kind as int,
                    pages@[k].text_position as int,
                    pages@[k].device_place,
                    pages@[k].step,
                ),
            forall|j: int|
                0 <= j < p.windows@.len() ==> held_out(
                    at.2,
                    copy,
                    WINDOW as int,
                    (#[trigger] p.windows@[j]).1,
                ),
            forall|k: int|
                0 <= k < pages@.len() ==> held_out(
                    at.2,
                    copy,
                    (#[trigger] pages@[k]).kind as int,
                    pages@[k].device_place,
                ),
        decreases p.windows@.len() - j,
    {
        let (i, device_place) = p.windows[j];
        assert(p.windows@[j as int].0 < p.marks@.len());
        if let Some(host_place) = marks[i].1.window {
            assert(whose@.page_at(
                at.2,
                WINDOW as int,
                place - i,
                device_place,
                p.marks@[i as int].step,
            ));
            pages.push(
                OffloadItem {
                    kind: WINDOW,
                    text_position: (place - i) as u32,
                    device_place,
                    host_place,
                    step: p.marks[i].step,
                },
            );
        }
        j += 1;
    }
    let recurrent_state = match find_state_move(p, moves) {
        Some(m) => {
            let after = p.state_after;
            proof {
                lemma_one_move_is_out(at.2, host_pools, p.recurrent_state, moves@, m);
                assert(whose@.page_at(
                    at.2,
                    0,
                    place - after,
                    p.device_pages@[after as int],
                    p.marks@[after as int].step,
                ));
                lemma_mul_inequality(1, place + 1 - after, size as int);
                lemma_mul_inequality(place + 1 - after, place + 1, size as int);
            }
            Some(
                OffloadItem {
                    kind: STATE,
                    text_position: ((place - after + 1) * size - 1) as u32,
                    device_place: m.device_place,
                    host_place: m.host_place,
                    step: p.marks[after].step,
                },
            )
        },
        None => None,
    };
    let g = OffloadList { pages, recurrent_state, steps: (place + 1) * size, whose };
    proof {
        reveal(offload_list_valid);
    }
    g
}

impl HostCache {
    /// **The state of the offloads.** While a request waits for a restore, no offload is submitted
    /// or requested ([`EngineHandle::choose_offload`]), so an earlier refusal says nothing. A
    /// caller that needs room then waits as for an offload in flight. That wait ends: a request
    /// that waits for a restore has a request slot and all its places, and needs no more room.
    pub(super) fn offload_status(&self) -> (c: OutCopies) {
        if self.out.is_some() || !self.waits.is_empty() {
            OutCopies::InFlight
        } else if self.full {
            OutCopies::Full
        } else {
            OutCopies::MayGo
        }
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **The mover's request slot takes what is offloaded** (`RequestSlotPages::launch_offload`).
    /// `false`: the copy was not submitted, and nothing changed.
    fn begin_offload_from_request_slot(
        &mut self,
        copy: u64,
        q: usize,
        p: &Piece,
        host_pools: &mut HostCachePools,
        moves: &mut Vec<KeptMove>,
    ) -> (ok: bool)
        requires
            old(self).inv() && old(host_pools).inv() && p.is_well_formed() && windows_alone(*p) && (
            p.windows@.len() > 0 ==> WINDOW < old(self).pages().stores().count()),
            forall|k: int|
                0 <= k < old(host_pools).kinds().len() ==> copy > (#[trigger] old(
                    host_pools,
                ).kinds()[k]).last_launched_invocation(),
        ensures
            final(self).only_pages(*old(self)) && final(host_pools).inv(),
            !ok ==> *final(host_pools) == *old(host_pools),
            ok ==> {
                &&& final(host_pools).kinds().len() == old(host_pools).kinds().len()
                &&& forall|k: int|
                    0 <= k < old(host_pools).kinds().len() ==> (
                    #[trigger] final(host_pools).kinds()[k]).last_launched_invocation() == copy
                        && final(host_pools).kinds()[k].pages() == old(
                        host_pools,
                    ).kinds()[k].pages()
                &&& forall|j: int|
                    0 <= j < final(moves)@.len() ==> newly_filled(
                        *old(host_pools),
                        *final(host_pools),
                        #[trigger] final(moves)@[j],
                    )
                &&& forall|i: int, j: int|
                    0 <= i < j < final(moves)@.len() ==> (#[trigger] final(moves)@[i]).kind != (
                    #[trigger] final(moves)@[j]).kind || final(moves)@[i].host_place
                        != final(moves)@[j].host_place
                // Each page of the piece has its move, in its store. The mover has what a move
                // takes (`is_out`), and holds it until the end of the transfer.
                &&& forall|i: int|
                    0 <= i < p.device_pages@.len() ==> has_move(
                        final(moves)@,
                        PAGE as int,
                        #[trigger] p.device_pages@[i],
                    )
                &&& forall|j: int|
                    0 <= j < p.windows@.len() ==> has_move(
                        final(moves)@,
                        WINDOW as int,
                        (#[trigger] p.windows@[j]).1,
                    )
                // It holds each page, in its store, until the end of the copy is reported, and no
                // record writes one any more.
                &&& forall|i: int|
                    0 <= i < p.device_pages@.len() ==> held_out(
                        final(self).pages(),
                        copy,
                        0,
                        #[trigger] p.device_pages@[i],
                    )
                &&& forall|j: int|
                    0 <= j < p.windows@.len() ==> held_out(
                        final(self).pages(),
                        copy,
                        WINDOW as int,
                        (#[trigger] p.windows@[j]).1,
                    )
                &&& p.recurrent_state is Some ==> (
                final(self).pages().stores().units() matches Some(u) && u.next_unit_words(
                    q as int,
                ).read_unit <= u32::MAX && final(self).pages().copy_holds().contains(
                    CopyHold {
                        copy,
                        store: -1,
                        page: u.next_unit_words(q as int).read_unit as u32,
                        alone: false,
                    },
                ))
                // What the cells hold is unchanged, and the state that is offloaded is the one that
                // is named.
                &&& final(self).pages().log() == old(self).pages().log()
                    && final(self).pages().same_sizes(old(self).pages())
                &&& forall|j: int|
                    0 <= j < final(moves)@.len() ==> final(self).pages().is_out(
                        *old(host_pools),
                        *final(host_pools),
                        q as int,
                        p.recurrent_state,
                        #[trigger] final(moves)@[j],
                    )
            },
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_pages();
            self.lemma_only_itself();
        }
        let mut pages: Ragged<u32> = Ragged::new();
        pages.push_row(p.device_pages.as_slice());
        let windows = window_pages(p);
        if self.pages.stores_here() > 1 {
            pages.push_row(windows.as_slice());
        }
        assert forall|e: int| 0 <= e < pages@.len() implies (
        #[trigger] pages@[e]).no_duplicates() by {
            if e == 1 {
                assert forall|j: int, l: int| 0 <= j < l < windows@.len() implies windows@[j]
                    != windows@[l] by {
                    assert(p.windows@[j].1 != p.windows@[l].1);
                }
            }
        }
        let ghost was = *host_pools;
        let ok = self.pages.launch_offload(
            copy,
            q,
            &pages,
            p.recurrent_state,
            host_pools,
            moves,
        ).is_ok();
        proof {
            old(self).lemma_pages_waited(*self);
            if ok {
                reveal(RequestSlotPages::goes_out);
                self.seen.lemma_pages_kept(self.steps, old(self).pages, self.pages);
                full::lemma_same_steps(old(self).pages, self.pages);
                self.full.lemma_stays(old(self).pages, self.pages);
                self.recurrent_states.lemma_stay(old(self).pages, self.pages);
                assert forall|j: int| 0 <= j < moves@.len() implies newly_filled(
                    was,
                    *host_pools,
                    #[trigger] moves@[j],
                ) && self.pages.is_out(
                    was,
                    *host_pools,
                    q as int,
                    p.recurrent_state,
                    moves@[j],
                ) by {
                    assert(self.pages.is_out(
                        was,
                        *host_pools,
                        q as int,
                        p.recurrent_state,
                        moves@[j],
                    ));
                }
                assert forall|i: int| 0 <= i < p.device_pages@.len() implies has_move(
                    moves@,
                    PAGE as int,
                    #[trigger] p.device_pages@[i],
                ) && held_out(self.pages, copy, 0, p.device_pages@[i]) by {
                    assert(pages@[0][i] == p.device_pages@[i]);
                }
                assert forall|j: int| 0 <= j < p.windows@.len() implies has_move(
                    moves@,
                    WINDOW as int,
                    (#[trigger] p.windows@[j]).1,
                ) && held_out(self.pages, copy, WINDOW as int, p.windows@[j].1) by {
                    assert(pages@[WINDOW as int][j] == windows@[j]);
                }
            }
        }
        ok
    }

    /// **The end of a copy of request slot `q` was seen** (`RequestSlotPages::transfer_ended`), an
    /// offload or a restore. The request slot holds nothing for it any longer, and what every other
    /// copy holds stays held (`RequestSlotPages::ways`). So the caller has to know that each record
    /// of this copy is over. Returns the state of the transfer.
    pub(super) fn observe_request_slot_transfer_end(
        &mut self,
        copy: u64,
        q: usize,
        good: bool,
    ) -> (t: TransferProgress)
        requires
            old(self).inv(),
        ensures
            final(self).only_copy_completed(*old(self), copy),
            // **The request runs only with all of its token sequence in every store**, and the
            // state if the model keeps states: the last copy of the transfer ended, and each copy
            // succeeded.
            t is Runnable ==> good && !old(self).pages().failed_or_cancelled(q as int) && old(
                self,
            ).pages().copies(q as int) == seq![copy] && restore::all_there(
                final(self).pages(),
                q as int,
            ) && final(self).pages().goes_on(q as int),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(others_same);
            self.lemma_pages();
            self.lemma_only_itself();
            self.lemma_only_copy_completed(*self, copy);
        }
        let x = &mut self.pages;
        let ghost was = *x;
        // Nothing else empties the request slot of a copy.
        if !x.is_assigned(q) {
            return TransferProgress::Unknown;
        }
        let t = x.transfer_ended(copy, q, good);
        if matches!(t, TransferProgress::Vacated) {
            self.full.left(q, Ghost(was), Ghost(*x));
        }
        proof {
            let now = self.pages;
            old(self).lemma_pages_waited(*self);
            self.seen.lemma_pages_kept(self.steps, was, now);
            if !(t is Vacated) {
                if t is Runnable {
                    was.lemma_judged(q as int);
                    reveal(restore::all_there);
                }
                full::lemma_same_steps(was, now);
                self.full.lemma_stays(was, now);
            }
            self.recurrent_states.lemma_stay(was, now);
        }
        t
    }

    /// The marks `of` from index `from` on have to be offloaded again, in the order in which they
    /// were handed out.
    fn requeue_offloads<C: PrefixMarks>(
        &self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        of: &[MarkId],
        from: usize,
    )
        requires
            self.inv() && old(a).inv(self.name()),
        ensures
            final(a).inv(self.name()),
    {
        // Each is put at the front of the queue, so the last one is put there first.
        let mut i: usize = of.len();
        while i > from
            invariant
                a.inv(self.name()) && i <= of@.len(),
            decreases i,
        {
            i -= 1;
            let _no = a.note_host_place_event(
                of[i],
                HostPlaceEvent::OffloadFailed,
                Ghost(self.name()),
            );
        }
    }

    /// **The part of the piece that one copy takes: its first pages, as far as they belong to one
    /// token sequence**, and the state if it is after one of them. The others need a copy of their
    /// own, so they are offered again. Returns how many pages of the token sequence precede the
    /// first page of the piece, which is the last one in the token sequence; how many steps a page
    /// has; and to which token sequence they belong. `None`: there is no such page, and all are
    /// offered again.
    fn one_text<C: PrefixMarks>(
        &self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        p: &mut Piece,
    ) -> (r: Option<(usize, usize, Ghost<RequestTextPages>)>)
        requires
            self.inv() && old(a).inv(self.name()) && old(p).is_well_formed() && old(
                a,
            ).windowed_pages_owned(*old(p)),
        ensures
            final(a).inv(self.name()) && final(p).is_well_formed(),
            r matches Some((place, size, w)) ==> {
                &&& size == self.pages().sizes()[0] && w@.right(self.steps(), self.pages())
                &&& 0 < final(p).device_pages@.len() <= place + 1 && w@.chain.len() == (place + 1)
                    * size && (place + 1) * size <= u32::MAX
                &&& all_of(w@, self.pages(), *final(p), final(p).marks@.len() as int, place as int)
                &&& final(p).recurrent_state matches Some(s) ==> final(p).marks@.len()
                    > final(p).state_after && s == final(p).marks@[final(p).state_after as int].step
                    && self.pages().stores().count() == STATE
            },
    {
        proof {
            self.lemma_pages();
        }
        let run = match self.pages.reusable_prefix_shape() {
            Some((size, _, _)) => match self.ask_run(a, p) {
                Some((n, place, w)) => if place < u32::MAX as usize / size {
                    Some((n, place, size, w))
                } else {
                    None
                },
                None => None,
            },
            _ => None,
        };
        let Some((n, place, size, whose)) = run else {
            self.requeue_offloads(a, p.marks.as_slice(), 0);
            return None;
        };
        self.requeue_offloads(a, p.marks.as_slice(), n);
        let ghost had = *p;
        cut_to(p, n);
        // Several stores of pages are not combined with states (`open_host_cache`).
        if let Some(s) = p.recurrent_state {
            if p.state_after >= p.marks.len() || s != p.marks[p.state_after].step
                || self.pages.stores_here() != 1 {
                p.recurrent_state = None;
            }
        }
        proof {
            // One more page still ends within the pages that `u32::MAX` steps fill.
            lemma_remainder_lower(u32::MAX as int, size as int);
            lemma_mul_inequality(place + 1, u32::MAX as int / size as int, size as int);
            lemma_cut_is_of(whose@, self.pages, had, *p, n as int, place as int);
        }
        Some((place, size, whose))
    }

    /// **Submits the piece**, as copy `at.0` and through the request slot `at.1`: its marks with
    /// the places that they get, and what is copied where. `of`: what [`Self::one_text`] says of
    /// the piece. `newest`: the copy before this one. `None`: it was not submitted, and nothing
    /// changed.
    fn takes_out(
        &mut self,
        at: (u64, usize),
        places: &mut HostCachePools,
        p: &Piece,
        of: (usize, usize, Ghost<RequestTextPages>),
        Ghost(newest): Ghost<u64>,
    ) -> (r: Option<(Vec<(MarkId, HostCachePlaces)>, OffloadList)>)
        requires
            old(self).inv() && old(places).inv() && heard_by(*old(places), newest) && at.0 > newest
                && p.is_well_formed(),
            of.1 == old(self).pages().sizes()[0] && of.2@.right(
                old(self).steps(),
                old(self).pages(),
            ) && of.2@.chain.len() == (of.0 + 1) * of.1 && (of.0 + 1) * of.1 <= u32::MAX,
            0 < p.device_pages@.len() <= of.0 + 1 && all_of(
                of.2@,
                old(self).pages(),
                *p,
                p.marks@.len() as int,
                of.0 as int,
            ),
            p.recurrent_state matches Some(s) ==> p.state_after < p.marks@.len() && s
                == p.marks@[p.state_after as int].step && old(self).pages().stores().count()
                == STATE,
        ensures
            final(self).only_pages(*old(self)) && final(places).inv(),
            r is None ==> *final(places) == *old(places),
            r matches Some((marks, g)) ==> are_filled(*final(places), marks@, 0) && heard_by(
                *final(places),
                at.0,
            ) && offload_list_valid(final(self).steps(), final(self).pages(), g),
            r matches Some((marks, g)) ==> forall|i: int|
                0 <= i < g.pages@.len() ==> held_out(
                    final(self).pages(),
                    at.0,
                    (#[trigger] g.pages@[i]).kind as int,
                    g.pages@[i].device_place,
                ),
            r matches Some((marks, g)) ==> (g.recurrent_state matches Some(s)
                ==> final(self).pages().copy_holds().contains(
                CopyHold { copy: at.0, store: -1, page: s.device_place, alone: false },
            )),
    {
        let (copy, q) = at;
        let ghost (was, had) = (*self, *places);
        proof {
            reveal(heard_by);
            // A windowed page is in a store after the first, so without such a store there is none.
            assert(p.windows@.len() > 0 ==> p.windows@[0].0 < p.marks@.len());
        }
        let mut moves: Vec<KeptMove> = Vec::new();
        if !self.begin_offload_from_request_slot(copy, q, p, places, &mut moves) {
            return None;
        }
        let marks = marks_of(p, moves.as_slice(), Ghost(had), Ghost(*places));
        let g = build_offload_list(
            p,
            of,
            (marks.as_slice(), moves.as_slice()),
            Ghost((was.steps, was.pages, self.pages, copy)),
            Ghost((had, *places, q as int)),
        );
        proof {
            if let Some(s) = g.recurrent_state {
                assert(s.device_place == (self.pages.stores().units()->0).next_unit_words(
                    q as int,
                ).read_unit as u32);
            }
        }
        Some((marks, g))
    }

    /// **Offloads up to `most` pages of one token sequence, as copy `copy`**: what is copied where,
    /// and to which token sequence it belongs (`offload_list_valid`). A copy has at most one state,
    /// the one after one of its pages, since the mover holds one.
    ///
    /// `None` in these cases: an offload is in flight already; a request waits for a restore; a
    /// copy with this number or a later one was submitted before; the mover gets no request slot;
    /// there is no token sequence to offload, or no place in the host cache; or there is enough
    /// room without it. There is enough room if `enough` pages are free or in the host cache too,
    /// and the states that are only on the GPU leave as large a part of their places. With
    /// `u32::MAX` there never is. A caller that lacks room passes that, since a copied page can be
    /// evicted only from the end of its token sequence.
    ///
    /// **A transfer of several records has one number**, and ends with its LAST record: until then
    /// the mover holds all that the transfer reads. The sender names that record after it was
    /// submitted (`HostCache::set_offload_end`), and before that the transfer has no end.
    ///
    /// This call does not say what the places hold. Which record filled a place is reported once
    /// that record was submitted (`HostCache::fills`).
    pub fn choose_offload<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        f: &mut HostCache,
        most: usize,
        enough: usize,
        copy: u64,
    ) -> (g: Option<OffloadList>)
        requires
            old(self).inv() && old(a).inv(old(self).name()) && old(f).inv(),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()) && final(f).inv()
                && final(f).same_filled_places(old(f)),
            g is None ==> final(f).pending_offload() == old(f).pending_offload(),
            g matches Some(g) ==> offload_list_valid(final(self).steps(), final(self).pages(), g),
            // No other offload is in flight, and the mover holds each page, in its own store, until
            // the end is reported.
            g is Some ==> old(f).pending_offload() is None && final(f).pending_offload() == Some(
                (copy, u64::MAX),
            ),
            g matches Some(g) ==> forall|i: int|
                0 <= i < g.pages@.len() ==> final(self).pages().copy_holds().contains(
                    CopyHold {
                        copy,
                        store: (#[trigger] g.pages@[i]).kind as int,
                        page: g.pages@[i].device_place,
                        alone: false,
                    },
                ),
            // And it holds the unit of the state, which is listed under store -1.
            g matches Some(g) ==> (g.recurrent_state matches Some(s)
                ==> final(self).pages().copy_holds().contains(
                CopyHold { copy, store: -1, page: s.device_place, alone: false },
            )),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_only_itself();
            self.lemma_pages();
            reveal(HostCache::same_filled_places);
        }
        // A request that waits for a restore needs its places in the host cache unchanged.
        if f.out.is_some() || !f.waits.is_empty() || copy <= f.newest {
            return None;
        }
        // There is room, or it can be made without a loss. The same holds for the states, for which
        // the GPU has far fewer places, and for the windowed pages.

        if self.pages.stores_here() > 0 && self.pages.has_room_for(
            PAGE,
            a.lossless_eviction_count(),
            enough,
        ) && self.states_fit(a, f.device_limits, enough) && self.windows_fit(a, enough) {
            // No offload is needed, so an earlier refusal does not count any more.
            f.full = false;
            return None;
        }
        if !f.transfer_slot_idle {
            // The mover takes a unit while one is free. No kept state is freed for it.
            f.transfer_slot_idle = self.claim_request_slot(f.mover);
            if !f.transfer_slot_idle {
                f.full = true;
                return None;
            }
        }
        let ghost had = f.places;
        let mut p = self.ask_piece(a, &mut f.places, most);
        proof {
            lemma_heard_still(f.places, had, f.newest);
        }
        if p.device_pages.is_empty() {
            f.full = p.full;
            return None;
        }
        let Some((place, size, whose)) = self.one_text(a, &mut p) else {
            f.full = true;
            return None;
        };
        let Some((marks, g)) = self.takes_out(
            (copy, f.mover),
            &mut f.places,
            &p,
            (place, size, whose),
            Ghost(f.newest),
        ) else {
            self.requeue_offloads(a, p.marks.as_slice(), 0);
            f.full = true;
            return None;
        };
        proof {
            lemma_rising_on(f.going@, f.newest, copy);
            assert forall|i: int|
                0 <= i < g.pages@.len() implies self.pages().copy_holds().contains(
                CopyHold {
                    copy,
                    store: (#[trigger] g.pages@[i]).kind as int,
                    page: g.pages@[i].device_place,
                    alone: false,
                },
            ) by {
                assert(held_out(
                    self.pages,
                    copy,
                    g.pages@[i].kind as int,
                    g.pages@[i].device_place,
                ));
            }
        }
        f.newest = copy;
        f.transfer_slot_idle = false;
        f.full = false;
        f.out = Some((copy, marks));
        f.until = u64::MAX;
        Some(g)
    }

    /// **Evicts pages of the cache from the GPU until `want.0` are free or will be, and `want.1` of
    /// the windowed store. Pages that are in the host cache too go first, since nothing is lost
    /// with them.** A token sequence without a copy is dropped only if no offload is in flight and
    /// none can start. Otherwise the request that needs the room waits for that offload and causes
    /// it: fewer pages are free than it wants, and the next `Self::choose_offload` is called with
    /// `u32::MAX`.
    ///
    /// `own`: the prompt of the request that needs the room. Its pages stay, since it would only
    /// have to restore them again. So it can happen that nothing is evicted although room is short,
    /// for example if that token sequence is the only idle one. Then the request begins after what
    /// is on the GPU.
    ///
    /// Returns how many pages were evicted, and how many there are of each kind; `usize::MAX` for
    /// windowed pages if the model has no such store.
    pub fn make_device_room<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        f: &HostCache,
        want: (usize, usize),
        own: Option<(&[u8], usize)>,
    ) -> (n: (usize, (usize, usize)))
        requires
            old(self).inv() && old(a).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()),
    {
        self.ask_device_room(a, want, own, f.offload_status())
    }

    /// **The host has seen the end of the offload.** `good`: its result counts. The caller states
    /// both, from the ends that the path has seen and the record's result. If it counts, the marks
    /// are in the host's memory too; otherwise they have to be offloaded again. The mover is empty
    /// again and keeps its request slot.
    pub(super) fn observe_offload_end<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        f: &mut HostCache,
        good: bool,
    )
        requires
            old(self).inv() && old(a).inv(old(self).name()) && old(f).inv() && old(
                f,
            ).pending_offload() is Some,
        ensures
            final(self).only_copy_completed(*old(self), (old(f).pending_offload()->0).0)
                && final(a).inv(final(self).name()) && final(f).inv()
                && final(f).same_filled_places(old(f)) && final(f).pending_offload() is None,
    {
        proof {
            reveal(HostCache::same_filled_places);
        }
        let Some((copy, marks)) = f.out.take() else {
            return;
        };
        let _left = self.observe_request_slot_transfer_end(copy, f.mover, good);
        let ghost completed = *self;
        // The mover keeps a unit. With proposed tokens the steps of a record hold all free units
        // whenever this is called, so it would never get one again.
        f.transfer_slot_idle = self.claim_or_reclaim_request_slot(f.mover, true);
        proof {
            self.lemma_only_copy_completed_on(completed, *old(self), copy);
        }
        let mut i: usize = 0;
        while i < marks.len()
            invariant
                i <= marks@.len() && a.inv(self.name()) && f.places.inv() && heard_by(
                    f.places,
                    f.newest,
                ) && are_filled(f.places, marks@, i as int) && f.out is None && f.filled_by == old(
                    f,
                ).filled_by && rising(f.going@, f.newest),
            decreases marks@.len() - i,
        {
            let (of, at) = marks[i];
            // A mark that was removed meanwhile has no place there: its number may belong to
            // another mark.
            let stays = a.note_host_place_event(
                of,
                if good {
                    HostPlaceEvent::Offloaded(at)
                } else {
                    HostPlaceEvent::OffloadFailed
                },
                Ghost(self.name()),
            );
            f.settles(Ghost(marks@), i, at, stays);
            i += 1;
        }
        f.frees();
    }
}

/// `heard_by` still holds if no pool was told of another copy.
proof fn lemma_heard_still(now: HostCachePools, was: HostCachePools, newest: u64)
    requires
        same_copies(now, was) && heard_by(was, newest),
    ensures
        heard_by(now, newest),
{
    reveal(same_copies);
    reveal(heard_by);
    assert forall|k: int| 0 <= k < now.kinds().len() implies (
    #[trigger] now.kinds()[k]).last_launched_invocation() <= newest by {
        assert(was.kinds()[k].last_launched_invocation() <= newest);
    }
}

} // verus!
