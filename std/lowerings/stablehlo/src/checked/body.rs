//! **The whole body: each node, and what the nodes ask of the ports** (`check_body`). A node is
//! held against its note ([`super::nodes`]) and writes down what it takes of a port; each of these
//! is asked here, once: that the port reads the operand ([`super::ports`]), and of row numbers that
//! they name rows of their table ([`super::named`]). If nothing is refused, no node of the body
//! owes anything, and every chip has the value of each join, which the outputs build on
//! (`body_right`).
use super::asked::No;
use super::fed::{check_first_picks, check_first_tokens};
use super::held::{NodesAsked, PortRead};
#[cfg(verus_keep_ghost)]
use super::held::{all_stand, lemma_nodes_shown, lemma_unit, node_right, HeldAgainst, PortAsked};
use super::named::check_named;
#[cfg(verus_keep_ghost)]
use super::named::is_answered;
use super::nodes::check_nodes;
#[cfg(verus_keep_ghost)]
use super::nodes::nodes_shown;
#[cfg(verus_keep_ghost)]
use super::outputs::joins_everywhere;
use super::ports::{some::check_some_of, weighed::check_read, words::check_words};
#[cfg(verus_keep_ghost)]
use super::ports::{is_held, port_right};
#[cfg(verus_keep_ghost)]
use crate::proofs::compose::Lowered;
use vstd::prelude::*;

verus! {

/// **The body is right**: in each unit that is this module for this contract, by a model and a
/// reading of bytes that the plan's tables stand for, no node owes anything, and every chip has
/// each join. And of a choice every row is known, whatever was chosen.
#[verifier::opaque]
pub(crate) open spec fn body_right(h: HeldAgainst) -> bool {
    forall|u: Lowered| #[trigger]
        h.is_unit(u) ==> nodes_shown(u) && joins_everywhere(u, h.f.noted(), h.who) && draws_known(
            h,
            u,
        )
}

/// Every row of what a choice gave is known, by the note.
#[verifier::opaque]
pub(crate) open spec fn draws_known(h: HeldAgainst, u: Lowered) -> bool {
    forall|b: int| 0 <= b < h.c.body@.len() && h.is_drawn(b) ==> #[trigger] u.always_known(b)
}

/// What a node asks of a port was asked of it, and is so.
spec fn is_shown(h: HeldAgainst, ask: PortAsked) -> bool {
    &&& port_right(
        h.f.it().program(),
        h.c,
        h.codecs,
        (ask.port as int, ask.chip as int),
        ask.read.meaning(h.f.values()),
    )
    &&& is_answered(h, ask)
    &&& forall|u: Lowered| #[trigger]
        is_held(u, h.f.it().program(), h.c, h.codecs) ==> ask.read.in_every_row(u, h.f.values())
}

/// The nodes and the ports together are the body.
proof fn lemma_body(h: HeldAgainst, asks: Seq<PortAsked>)
    requires
        h.who.nodes@.len() == h.c.body@.len(),
        forall|b: int| 0 <= b < h.c.body@.len() ==> #[trigger] node_right(h, asks, b),
        forall|n: int| 0 <= n < asks.len() ==> is_shown(h, #[trigger] asks[n]),
    ensures
        body_right(h),
{
    reveal(body_right);
    assert forall|u: Lowered| #[trigger] h.is_unit(u) implies nodes_shown(u) && joins_everywhere(
        u,
        h.f.noted(),
        h.who,
    ) && draws_known(h, u) by {
        let f = h.f.values();
        lemma_unit(h, u);
        assert(is_held(u, h.f.it().program(), h.c, h.codecs)) by {
            reveal(HeldAgainst::is_unit);
        }
        assert(all_stand(asks, u, f)) by {
            reveal(all_stand);
            assert forall|n: int| 0 <= n < asks.len() implies (#[trigger] asks[n]).stands(u, f) by {
                assert(is_shown(h, asks[n]));
                reveal(port_right);
                reveal(is_answered);
            }
        }
        lemma_nodes_shown(h, u, asks);
        reveal(draws_known);
    }
}

/// Whether something is refused of node `b` already.
fn is_refused(refused: &[(usize, No)], b: usize) -> (r: bool)
    ensures
        r ==> refused@.len() > 0,
{
    let mut k: usize = 0;
    while k < refused.len()
        invariant
            k <= refused@.len(),
        decreases refused@.len() - k,
    {
        if refused[k].0 == b {
            return true;
        }
        k += 1;
    }
    false
}

/// **Which nodes of the body are refused, and why**: of each the first thing that is wrong. None is
/// if the body is right.
pub(crate) fn check_body(x: NodesAsked<'_>) -> (r: Vec<(usize, No)>)
    requires
        x.right(),
    ensures
        r@.len() == 0 ==> body_right(x.held()),
{
    let (asks, mut refused) = check_nodes(x);
    let ghost h = x.held();
    let ghost all_nodes = forall|b: int|
        0 <= b < h.c.body@.len() ==> #[trigger] node_right(h, asks@, b);
    let mut k: usize = 0;
    while k < asks.len()
        invariant
            x.right() && k <= asks@.len(),
            h == x.held(),
            refused@.len() == 0 ==> all_nodes,
            refused@.len() == 0 ==> forall|n: int| 0 <= n < k ==> is_shown(h, #[trigger] asks@[n]),
        decreases asks@.len() - k,
    {
        let ask = &asks[k];
        k += 1;
        if is_refused(&refused, ask.node) {
            continue;
        }
        if ask.port >= x.asked.contract.inputs.len() {
            refused.push((ask.node, "a port that the contract has not"));
            continue;
        }
        let at = (ask.port, ask.chip);
        let said = match ask.read {
            PortRead::Operand { x: v, bits_of } => check_read(x, at, v, bits_of),
            PortRead::SomeOf { x: v, first, count } => {
                check_some_of(x.asked, x.steps, at, (v, first, count))
            },
            PortRead::InWords { x: v } => check_words(x.asked, x.steps, at, v),
            PortRead::FirstTokens { leaf } => check_first_tokens(x.asked, x.steps, at, leaf),
            PortRead::FirstPicks { has, picks } => {
                check_first_picks(x.asked, x.steps, at, (has, picks))
            },
        };
        if let Err(why) = said {
            refused.push((ask.node, why));
            continue;
        }
        if let Err(why) = check_named(x, ask) {
            refused.push((ask.node, why));
        }
    }
    proof {
        if refused@.len() == 0 {
            lemma_body(h, asks@);
        }
    }
    refused
}

} // verus!
