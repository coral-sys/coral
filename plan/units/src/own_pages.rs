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
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
#[cfg(verus_keep_ghost)]
use crate::paged_read::*;
use crate::read_at_token::*;
use crate::read_points::*;
#[cfg(verus_keep_ghost)]
use crate::request_tokens::lemma_one_owner;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{closing_place, lemma_closed_below, lemma_place_page};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound};
use vstd::prelude::*;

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

} // verus!
#[cfg(test)]
mod tests {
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
