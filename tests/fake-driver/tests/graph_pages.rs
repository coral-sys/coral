//! **Where the layers of a store of pages lie on a GPU** (`graph_order/pages.rs`), on made-up
//! buffers: every layer in one page, a region a layer, and regions whose pages have other bytes.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

#[path = "graph_order/pages.rs"]
#[allow(dead_code, reason = "what the walk over a step alone asks")]
mod pages;

use pages::{all_written, held_on, own_regions, pool_of, Model, Pages, Pools, States};
use std::collections::BTreeSet;

fn store(pools: &[(u64, u64)], count: u64, bytes: u64) -> Pages {
    pool_of(pools, count, Some(bytes)).unwrap_or_else(|why| panic!("{why}"))
}

/// Two kinds of rows in one store, 40 and 24 bytes a page, each in a region of its own: a byte is
/// found in its own region, by that region's page.
#[test]
fn regions_may_have_pages_of_other_bytes() {
    let p = store(&[(1000, 1400), (2000, 2240)], 10, 64);
    assert_eq!((&p.part[..], p.whole), (&[40, 24][..], None));
    assert_eq!(
        p.pieces(&[3, 4, 7]),
        [(1120, 80), (1280, 40), (2072, 48), (2168, 24)]
    );
    assert_eq!(
        (p.holds(1399), p.holds(1400), p.holds(2239), p.holds(2240)),
        (true, false, true, false)
    );
    assert_eq!(
        (p.in_page_0(1039), p.in_page_0(1040), p.in_page_0(2023)),
        (Some(0), None, Some(1))
    );
    let all = Pools(vec![p], false);
    assert!(!all.alike(), "its pages are no halves of K and V");
    assert_eq!(all.of(1285), (0, 7, 5, 20));
    assert_eq!(all.of(2171), (1, 7, 3, 12));
}

/// **Which pieces of a page a row changes**: K and V, or the half in which the row lies; and where
/// the layers of a store have parts of other sizes, the whole part, but of a layer with one entry
/// for a block of tokens only by the last row of a block. Two stores: a page is of one, and the
/// other's layers are not named.
#[test]
fn a_row_changes_the_pieces_that_it_lies_in() {
    let same = |by_rows, at| {
        let p = store(&[(1000, 1400), (2000, 2400)], 10, 80);
        Pools(vec![Pages { cells: 8, ..p }], true).changed_by((3, at), by_rows, None)
    };
    assert_eq!(same(false, 7), [(0, 3, 0), (0, 3, 1), (1, 3, 0), (1, 3, 1)]);
    assert_eq!(
        (same(true, 3), same(true, 4)),
        (vec![(0, 3, 0), (1, 3, 0)], vec![(0, 3, 1), (1, 3, 1)])
    );
    // Store 0 has entries for 4 tokens and for 8, store 1 a row of each token, in pages of other
    // bytes.
    let entries = store(&[(1000, 1400), (2000, 2240)], 10, 64);
    let entries = Pages {
        layers: vec![1, 3],
        blocks: vec![4, 8],
        cells: 8,
        ..entries
    };
    let rows = store(&[(5000, 5400), (6000, 6240)], 10, 64);
    let rows = Pages {
        first: 10,
        layers: vec![0, 2],
        cells: 8,
        ..rows
    };
    let all = Pools(vec![entries, rows], false);
    let by = |page, at| all.changed_by((page, at), true, None);
    assert_eq!(
        (by(2, 0), by(2, 3), by(2, 7)),
        (vec![], vec![(1, 2, 0)], vec![(1, 2, 0), (3, 2, 0)])
    );
    assert_eq!(
        (by(12, 0), by(20, 0)),
        (vec![(0, 12, 0), (2, 12, 0)], vec![])
    );
    // What lies there is told by the same pieces: the second half of a part is no piece of its own.
    assert_eq!(
        (all.piece_of(2059), all.piece_at(2048)),
        ((3, 2, 0), ("part", 24))
    );
    assert_eq!(all.kind_at(2048), "a page of store 0, blocks of 8");
    // The entries that a step ends: of the rows 2 to 7 of a page of store 0 one row ends a block of
    // 4 beside the one that ends both; a row of store 1 is none of its.
    let step: Vec<(u64, u32)> = (2..8).map(|at| (2, at)).chain([(12, 7)]).collect();
    assert_eq!(
        (all.0[0].ends(&step), all.0[1].ends(&step)),
        (vec![(1, 4, 2), (3, 8, 1)], vec![(0, 1, 1), (2, 1, 1)])
    );
}

/// The two forms that the served models have.
#[test]
fn layers_of_one_size_lie_as_they_did() {
    let whole = store(&[(1000, 1800), (1040, 1800)], 10, 80);
    assert_eq!(
        (whole.whole, whole.stride(1), whole.pieces(&[1, 2])),
        (Some(80), 80, vec![(1080, 160)])
    );
    let apart = store(&[(1000, 1400), (2000, 2400)], 10, 80);
    assert_eq!(
        (apart.whole, apart.stride(1), apart.pieces(&[1])),
        (None, 40, vec![(1040, 40), (2040, 40)])
    );
    let all = Pools(vec![whole], true);
    assert!(all.alike());
    assert_eq!(all.of(1125), (1, 1, 5, 20));
}

/// A region that is no whole number of pages, one without bytes, a layer that stands elsewhere in
/// the page, and pages of other bytes than the store says.
#[test]
fn a_store_that_lies_otherwise_is_refused() {
    let refused = |pools: &[(u64, u64)], count, bytes| {
        pool_of(pools, count, Some(bytes)).err().expect("refused")
    };
    assert!(refused(&[(1000, 1400), (2000, 2241)], 10, 64).contains("neither"));
    assert!(refused(&[(1000, 1400), (2000, 2000)], 10, 40).contains("neither"));
    assert!(refused(&[(1000, 1800), (1041, 1800)], 10, 80).contains("neither"));
    assert!(refused(&[(1000, 1400), (2000, 2240)], 10, 80).contains("the store says 80"));
    assert!(refused(&[(1000, 1400)], 0, 40).contains("without a page"));
    assert!(refused(&[], 10, 40).contains("without pages"));
}

/// What a made-up model keeps: a store of 6 pages with entries for 4 tokens (region 0) and for 8
/// (region 1), one of 5 pages with a row of each token (region 2), and 3 states (region 3).
const REGIONS: [(Option<u64>, u64); 4] = [(None, 0), (None, 0), (None, 1), (Some(3), 2)];
const MODEL: Model<'static> = Model {
    regions: &REGIONS,
    blocks: &[4, 8, 1, 1],
    stores: &[(0, 6, 64), (1, 5, 24)],
    cells: 8,
    halves: false,
};

/// Where the plans write every region that a GPU has.
const NONE: BTreeSet<usize> = BTreeSet::new();

/// The regions of each of eight GPUs, whose buffers are not alike: some hold two regions, one holds
/// a state in half the bytes that another has of it, one holds nothing, and the last one alone has
/// region 2.
fn eight() -> Vec<Vec<(usize, u64, u64)>> {
    let (a, b) = ((0, 1000, 1240), (1, 2000, 2144));
    let mut all = vec![
        vec![a, b],
        vec![a, (3, 3000, 3048)],
        vec![b, (3, 3000, 3024)],
        vec![],
    ];
    all.extend([vec![a], vec![b], vec![a, b], vec![(2, 1000, 1120)]]);
    all
}

/// **What each GPU keeps is read from its own buffers**, as many as there are and whatever each
/// holds: the pieces of a page and the bytes of a state are that GPU's, and nothing is divided by
/// their number.
#[test]
fn each_gpu_keeps_what_its_own_buffers_hold() {
    let on = |gpu: usize| {
        held_on((&eight()[gpu], &NONE), &MODEL).unwrap_or_else(|why| panic!("GPU {gpu}: {why}"))
    };
    let whole = on(0).0;
    assert_eq!(
        (
            &whole.0[0].layers[..],
            &whole.0[0].part[..],
            &whole.0[0].blocks[..]
        ),
        (&[0, 1][..], &[40, 24][..], &[4, 8][..])
    );
    assert!(
        whole.0[1].layers.is_empty() && whole.pieces(&[6]).is_empty(),
        "GPU 0 holds nothing of store 1"
    );
    // The same state in 16 bytes on one GPU and in 8 on another.
    assert_eq!(
        on(1).1,
        [States {
            at: 3000,
            bytes: 16,
            units: 3
        }]
    );
    assert_eq!(
        on(2).1,
        [States {
            at: 3000,
            bytes: 8,
            units: 3
        }]
    );
    assert!(on(3).0.pieces(&[0, 6]).is_empty() && on(3).1.is_empty());
    // Page 7 is the second one of store 1. The last GPU alone has it, and a row changes it there
    // alone.
    let last = on(7).0;
    assert_eq!(
        (last.pieces(&[7]), last.piece_of(1030), last.kind_at(1024)),
        (
            vec![(1024, 24)],
            (2, 7, 0),
            "a page of store 1, blocks of 1".into()
        )
    );
    let changed: Vec<usize> = (0..8)
        .filter(|g| !on(*g).0.changed_by((7, 0), true, None).is_empty())
        .collect();
    assert_eq!(changed, [7]);
}

/// **A region that no plan writes on a GPU is compared there and is due nowhere on it**.
#[test]
fn what_no_plan_writes_on_a_gpu_is_not_due_there() {
    let on = |idle: &[usize]| {
        let idle = idle.iter().copied().collect();
        held_on((&eight()[0], &idle), &MODEL)
            .unwrap_or_else(|why| panic!("{why}"))
            .0
    };
    let (all, less) = (on(&[]), on(&[0]));
    assert_eq!(all.changed_by((2, 7), true, None), [(0, 2, 0), (1, 2, 0)]);
    assert_eq!(less.changed_by((2, 7), true, None), [(1, 2, 0)]);
    assert_eq!(
        (all.0[0].ends(&[(2, 7)]).len(), less.0[0].ends(&[(2, 7)])),
        (2, vec![(1, 8, 1)])
    );
    assert_eq!(
        all.pieces(&[2]),
        less.pieces(&[2]),
        "its bytes are compared all the same"
    );
    // One that is written on no GPU is told by its number, however many have memory for it.
    assert!(all_written(&[vec![0, 1], vec![1]], 3)
        .expect_err("region 2")
        .contains("[2]"));
}

/// **A wrong byte on the last GPU, in what it alone holds, is seen there and on no other**: each
/// GPU's pieces are taken by its own buffers and compared. Taken by GPU 0's for all, it is seen
/// nowhere.
#[test]
fn a_wrong_byte_in_what_one_gpu_alone_holds_is_seen_by_its_rank() {
    let right: Vec<Vec<u8>> = (0..8)
        .map(|g| {
            (0..4000)
                .map(|i| u8::try_from((i * 7 + g) % 251).expect("small"))
                .collect()
        })
        .collect();
    let mut wrong = right.clone();
    wrong[7][1030] ^= 1;
    let red = |by: &dyn Fn(usize) -> usize| -> Vec<usize> {
        let pages = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let unlike = |g: &usize| {
            let of = held_on((&eight()[by(*g)], &NONE), &MODEL)
                .unwrap_or_else(|why| panic!("{why}"))
                .0
                .pieces(&pages);
            of.iter().any(|(at, n)| {
                let at = usize::try_from(*at).expect("small");
                right[*g][at..at + n] != wrong[*g][at..at + n]
            })
        };
        (0..8).filter(unlike).collect()
    };
    assert_eq!(red(&|g| g), [7]);
    assert_eq!(red(&|_| 5), [0; 0]);
}

/// A region that no GPU holds, one that the model does not have, a state that is no whole number of
/// bytes, a store that says another page than its GPU has, and a store that is none of the model's.
#[test]
fn a_layout_that_leaves_something_out_is_refused() {
    let on_each: Vec<Vec<usize>> = eight()
        .iter()
        .map(|held| held.iter().map(|x| x.0).collect())
        .collect();
    assert_eq!(all_written(&on_each, 4), Ok(()));
    assert!(all_written(&on_each[..7], 4)
        .expect_err("the last GPU left out")
        .contains("[2]"));
    let refused = |held: &[(usize, u64, u64)], m: &Model<'_>| {
        held_on((held, &NONE), m).err().expect("refused")
    };
    assert!(refused(&[(4, 0, 8)], &MODEL).contains("region 4"));
    assert!(refused(&[(3, 3000, 3049)], &MODEL).contains("3 states"));
    let other = Model {
        stores: &[(0, 6, 60), (1, 5, 24)],
        ..MODEL
    };
    assert!(refused(&eight()[0], &other).contains("the store says 60"));
    // A GPU that holds a part of the store is not held to the bytes of the whole.
    assert!(held_on((&eight()[4], &NONE), &other).is_ok());
    let fewer = Model {
        stores: &[(0, 6, 64)],
        ..MODEL
    };
    assert!(refused(&eight()[7], &fewer).contains("0 regions of 1"));
}

/// **A region lasts on a GPU only where every plan has it at one place, and calls that place by
/// it**. One that a GPU writes and no plan reads there is a step's own memory. Planted: each way of
/// not lasting.
#[test]
fn a_region_that_lies_elsewhere_in_another_plan_is_a_steps_own() {
    let plan = |of: &[(usize, &[usize])]| {
        of.iter()
            .map(|(at, l)| (*at, l.iter().copied().collect()))
            .collect::<Vec<_>>()
    };
    let own = |plans: &[Vec<(usize, BTreeSet<usize>)>]| {
        own_regions(plans).into_iter().collect::<Vec<_>>()
    };
    let one = plan(&[(0, &[0]), (1, &[5]), (2, &[13]), (3, &[])]);
    assert_eq!(own(&[one.clone(), one.clone()]), [0; 0]);
    // Another plan has two regions of one size the other way round, or one place further.
    assert_eq!(
        own(&[
            one.clone(),
            plan(&[(0, &[0]), (1, &[13]), (2, &[5]), (3, &[])])
        ]),
        [5, 13]
    );
    assert_eq!(
        own(&[one.clone(), plan(&[(0, &[0]), (2, &[5]), (3, &[13])])]),
        [5, 13]
    );
    // One place in all plans that name it, and another plan's storage lies there.
    assert_eq!(own(&[one.clone(), plan(&[(0, &[0]), (1, &[])])]), [5]);
    // A plan that has no memory for it, and one allocation with several regions in it: they last.
    assert_eq!(own(&[one, plan(&[(0, &[0])])]), [0; 0]);
    let joined = plan(&[(0, &[0, 1, 2])]);
    assert_eq!(own(&[joined.clone(), joined]), [0; 0]);
}
