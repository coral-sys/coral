//! [`take_out`] against a vendor made up here: a list of edges, and the ways in which its removal
//! goes wrong. This vendor takes every copy of an edge out at once and refuses an edge that is not
//! there, as ROCm's source does.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use super::*;
use std::cell::{Cell, RefCell};

type Edges = Vec<(usize, usize)>;

/// The status that a failing vendor call returns here.
const FAILED: c_int = 999;

/// What the vendor's removal does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Removal {
    AsAsked,
    /// All that was asked, but it reports a failure.
    ThenFails,
    /// With status 0: nothing.
    Nothing,
    /// With status 0: only the first edge asked for.
    TooLittle,
    /// With status 0: an edge that nobody named in place of the first one, so that the number left
    /// is right.
    Another,
    /// With status 0: all that was asked and one edge more.
    OneMore,
}

thread_local! {
    static EDGES: RefCell<Edges> = const { RefCell::new(Vec::new()) };
    static ASKED: RefCell<Edges> = const { RefCell::new(Vec::new()) };
    static DOES: Cell<Removal> = const { Cell::new(Removal::AsAsked) };
}

unsafe extern "C" fn get(_: Handle, from: *mut Handle, to: *mut Handle, n: *mut usize) -> c_int {
    EDGES.with_borrow(|edges| {
        // SAFETY: a writable count and, when the arrays are not null, `*n` writable slots in each.
        unsafe {
            if !from.is_null() {
                for (i, &(a, b)) in edges.iter().enumerate().take(*n) {
                    (*from.add(i), *to.add(i)) = (a as Handle, b as Handle);
                }
            }
            *n = edges.len();
        }
    });
    0
}

unsafe extern "C" fn remove(_: Handle, from: *const Handle, to: *const Handle, n: usize) -> c_int {
    // SAFETY: the caller's two arrays of `n` nodes.
    let asked: Edges = (0..n)
        .map(|i| unsafe { (*from.add(i) as usize, *to.add(i) as usize) })
        .collect();
    ASKED.with_borrow_mut(|a| a.extend(&asked));
    EDGES.with_borrow_mut(|edges| {
        let other = edges
            .iter()
            .copied()
            .find(|e| !asked.contains(e))
            .expect("an edge that nobody named");
        let out = match DOES.get() {
            Removal::AsAsked | Removal::ThenFails => asked,
            Removal::Nothing => vec![],
            Removal::TooLittle => asked[..1].to_vec(),
            Removal::Another => [&[other], &asked[1..]].concat(),
            Removal::OneMore => [&asked[..], &[other]].concat(),
        };
        for e in out {
            if !edges.contains(&e) {
                return FAILED;
            }
            edges.retain(|x| *x != e);
        }
        if DOES.get() == Removal::ThenFails {
            FAILED
        } else {
            0
        }
    })
}

/// Runs `take_out` on a graph with `edges` between nodes 1 to 9, where the backend names the edges
/// `named`. Each node is a call of its own, except that nodes 8 and 9 are one call. Returns the
/// result, the edges that the vendor was asked to take out, and the edges that are left.
fn taken(
    edges: &[(usize, usize)],
    named: &[usize],
    does: Removal,
) -> (Result<(), u32>, Edges, Edges) {
    EDGES.set(edges.to_vec());
    ASKED.set(vec![]);
    DOES.set(does);
    let calls: HashMap<usize, u64> = (1..=9).map(|n| (n, n.min(8) as u64)).collect();
    let null = std::ptr::null_mut();
    // SAFETY: both calls are this file's, which look at no graph.
    let r = unsafe {
        take_out(null, &calls, GetEdges::Plain(get), remove, &mut |_, _| {
            named.to_vec()
        })
    };
    (r.map_err(|e| e.code()), ASKED.take(), EDGES.take())
}

/// A chain with two edges that it implies, sorted: number 1 is `(1, 3)`, number 4 is `(3, 5)`.
const CHAIN: [(usize, usize); 6] = [(1, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 5)];
const LEFT: [(usize, usize); 4] = [(1, 2), (2, 3), (3, 4), (4, 5)];

#[test]
fn the_edges_named_go_and_the_others_stay() {
    let (r, asked, left) = taken(&CHAIN, &[1, 4], Removal::AsAsked);
    assert_eq!(
        (r, &asked[..], &left[..]),
        (Ok(()), &[(1, 3), (3, 5)][..], &LEFT[..])
    );
    let (r, asked, left) = taken(&CHAIN, &[], Removal::Nothing);
    assert_eq!(
        (r, asked, &left[..]),
        (Ok(()), vec![], &CHAIN[..]),
        "no edge named: no call"
    );
}

#[test]
fn an_edge_named_or_listed_twice_is_asked_for_once() {
    let (r, asked, left) = taken(&CHAIN, &[4, 1, 4], Removal::AsAsked);
    assert_eq!(
        (r, &asked[..], &left[..]),
        (Ok(()), &[(1, 3), (3, 5)][..], &LEFT[..])
    );
    let listed_twice = [&CHAIN[..], &[(1, 3)]].concat();
    let (r, asked, left) = taken(&listed_twice, &[1, 2, 5], Removal::AsAsked);
    assert_eq!(
        (r, &asked[..], &left[..]),
        (Ok(()), &[(1, 3), (3, 5)][..], &LEFT[..])
    );
    let (r, ..) = taken(&listed_twice, &[1], Removal::AsAsked);
    assert_eq!(
        r,
        Err(VendorError::INVALID_VALUE.code()),
        "one copy named and both gone"
    );
}

#[test]
fn a_removal_that_did_something_else_is_an_error() {
    let second_read = VendorError::INVALID_VALUE.code();
    for (does, code) in [
        (Removal::ThenFails, FAILED.cast_unsigned()),
        (Removal::Nothing, second_read),
        (Removal::TooLittle, second_read),
        (Removal::Another, second_read),
        (Removal::OneMore, second_read),
    ] {
        let (r, asked, left) = taken(&CHAIN, &[1, 4], does);
        assert_eq!((r, asked.len()), (Err(code), 2), "{does:?}");
        assert_eq!(
            left == LEFT,
            does == Removal::ThenFails,
            "{does:?}: {left:?}"
        );
        assert_eq!(
            left.len() == LEFT.len(),
            matches!(does, Removal::ThenFails | Removal::Another),
            "{does:?}: {left:?}"
        );
    }
}

#[test]
fn a_number_of_no_edge_and_an_edge_inside_a_call_are_refused_before_the_vendor() {
    let refused = |edges: &[(usize, usize)], named: &[usize], what: &str| {
        let (r, asked, left) = taken(edges, named, Removal::AsAsked);
        assert_eq!(
            (r, asked, &left[..]),
            (Err(VendorError::INVALID_VALUE.code()), vec![], edges),
            "{what}"
        );
    };
    refused(&CHAIN, &[1, 6], "a number past the last edge");
    refused(&CHAIN, &[usize::MAX], "no number of an edge");
    refused(&[(1, 8), (8, 9)], &[1], "an edge inside one call");
    refused(&[(1, 2), (2, 77)], &[1], "an edge to a node of no call");
}
