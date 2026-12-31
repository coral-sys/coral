//! What a runtime decides about lists that it was handed (`checks::read`): what is proved of a yes
//! says nothing of a no, so the lists that must pass stand here.
use super::*;
use crate::checks::read::{xnack_off, NodeList};
use crate::runtime::{in_any_order, rising};
use crate::RawAddr::{Device, MappedHost};

/// `n` bytes to `dst` from a place of its own.
fn up(dst: u64, n: usize) -> TakenCopy {
    let (dst, src) = (Device(dst), MappedHost(dst + (1 << 40)));
    TakenCopy {
        dst,
        src,
        n,
        runtime: 0,
        given_back: 0,
        unmaps: None,
    }
}

/// The same bytes the other way.
fn down(at: u64, n: usize) -> TakenCopy {
    let c = up(at, n);
    TakenCopy {
        dst: c.src,
        src: c.dst,
        ..c
    }
}

#[test]
fn pieces_with_targets_apart_pass_in_whatever_order_they_stand() {
    let lists = [
        ("none", vec![]),
        ("one", vec![up(64, 8)]),
        ("rising and touching", vec![up(64, 8), up(72, 8), up(80, 1)]),
        ("falling", vec![up(80, 1), up(72, 8), up(64, 8)]),
        ("mixed", vec![up(72, 8), up(200, 8), up(64, 8), up(100, 8)]),
        ("all down", vec![down(72, 8), down(64, 8)]),
    ];
    for (what, list) in lists {
        assert!(in_any_order(&list), "{what}");
    }
}

#[test]
fn a_list_whose_order_matters_is_refused() {
    let lists = [
        ("up and down", vec![up(64, 8), down(200, 8)]),
        ("one shared byte", vec![up(64, 8), up(71, 8)]),
        ("one shared byte, falling", vec![up(71, 8), up(64, 8)]),
        ("one target twice", vec![up(64, 8), up(64, 8)]),
    ];
    for (what, list) in lists {
        assert!(!in_any_order(&list), "{what}");
    }
}

/// Page retry is off only by the driver's own word for it.
#[test]
fn page_retry_is_off_only_where_the_name_says_so_and_not_the_other_too() {
    let off = [
        &b"gfx90a:sramecc+:xnack-"[..],
        b"gfx90a:xnack-",
        b"gfx90a:xnack-:sramecc+",
    ];
    assert!(off.iter().all(|n| xnack_off(n)));
    let on = [
        &b"gfx90a"[..],
        b"",
        b"xnack-",
        b"gfx90a:xnack+",
        b"gfx90a:xnack-:xnack+",
        b"gfx90a:xnack-x",
        b"gfx90a:nxnack-",
    ];
    assert!(on.iter().all(|n| !xnack_off(n)));
}

#[test]
fn a_node_has_the_place_at_which_the_driver_listed_it() {
    let list = |at: &[usize]| NodeList::of(at.to_vec(), rising(at.len(), |i| at[i]));
    let l = list(&[30, 10, 20]).unwrap();
    assert_eq!(
        [10, 20, 30, 40, 0].map(|h| l.place(h)),
        [Some(1), Some(2), Some(0), None, None]
    );
    assert!(l.has_all(&[20, 10]) && !l.has_all(&[20, 11]) && l.has_all(&[]));
    // Two edges between the same two nodes are two edges.
    let edges = l.edges(&[30, 30], &[10, 10]).unwrap();
    assert!(edges.len() == 2 && edges.iter().all(|e| (e.from, e.to) == (0, 1)));
    assert!(l.edges(&[30], &[11]).is_none() && l.edges(&[30], &[]).is_none());
    assert!(list(&[]).is_some() && list(&[7, 8, 7]).is_none());
}
