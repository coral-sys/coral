//! **The comparison of a round as it comes home, tested by itself**: it is `graph_order`'s
//! (tests/graph_order/home.rs), whose own program runs on a card. Each answer is held against a
//! plain comparison of the whole, byte by byte.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/home.rs"]
mod home;

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;
use home::{
    is_as_due, joined, listed_in, moved_by, others_named, plants, recorded_alike, seen_in, staying,
    words_are, own_lists, write_is_seen, Home, Maps, Run, Sorted, Unlike, MAP, MARKS, PIECE,
    PLANTED,
};

/// The bytes of a piece in these tests, so that a small round has many.
const SMALL: usize = 64;

fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut w = 0x9e37_79b9_7f4a_7c15 ^ seed;
    let mut next = || {
        w ^= w << 13;
        w ^= w >> 7;
        w ^= w << 17;
        w.to_le_bytes()[3]
    };
    (0..n).map(|_| next()).collect()
}

/// Runs of many lengths with padding between some of them; each fifth is scratch.
fn runs() -> (Vec<Run>, usize) {
    let (mut out, mut at) = (vec![], 3);
    for (i, bytes) in [1, 7, 64, 65, 200, 0, 63, 128, 9, 500, 1, 256, 31]
        .into_iter()
        .cycle()
        .take(40)
        .enumerate()
    {
        out.push(Run {
            at,
            bytes,
            counts: i % 5 != 4,
        });
        at += bytes + [0, 0, 5, 64, 1][i % 5];
    }
    (out, at + 11)
}

fn plain(want: &[u8], got: &[u8], runs: &[Run]) -> Unlike {
    let mut out = Unlike::default();
    for r in runs {
        for i in (r.at..r.at + r.bytes).filter(|i| want[*i] != got[*i]) {
            if r.counts {
                out.first = Some(out.first.map_or(i, |f| f.min(i)));
            } else {
                out.scratch = true;
            }
        }
    }
    out
}

fn asked(h: Home, want: &[u8], got: &[u8], runs: &[Run]) -> Unlike {
    h.unlike(want, runs, |at, b| {
        b.copy_from_slice(&got[at..at + b.len()]);
        Ok(())
    })
    .unwrap()
}

/// **One changed byte is told wherever it lies**, the first and the last of each run and of each
/// piece among them, by its place; in a scratch buffer as such; in the padding not at all. With no
/// thread and with some.
#[test]
fn one_changed_byte_is_told_at_its_place_and_nowhere_else() {
    let (runs, n) = runs();
    let want = noise(n, 1);
    for threads in [0, 1, 3] {
        let h = Home::new(threads, SMALL);
        assert_eq!(asked(h, &want, &want, &runs), Unlike::default());
        let (mut counted, mut scratch, mut padding) = (0, 0, 0);
        for i in 0..n {
            let mut got = want.clone();
            got[i] ^= 1;
            let u = asked(h, &want, &got, &runs);
            assert_eq!(u, plain(&want, &got, &runs), "byte {i}, {threads} threads");
            counted += usize::from(
                u == Unlike {
                    first: Some(i),
                    scratch: false,
                },
            );
            scratch += usize::from(
                u == Unlike {
                    first: None,
                    scratch: true,
                },
            );
            padding += usize::from(u == Unlike::default());
        }
        let bytes = |c: bool| {
            runs.iter()
                .filter(|r| r.counts == c)
                .map(|r| r.bytes)
                .sum::<usize>()
        };
        assert_eq!(
            (counted, scratch, padding),
            (bytes(true), bytes(false), n - bytes(true) - bytes(false))
        );
    }
}

/// Many changed bytes: the first that counts, and scratch beside it.
#[test]
fn of_many_changed_bytes_the_first_is_told() {
    let (runs, n) = runs();
    let want = noise(n, 2);
    let h = Home::new(3, SMALL);
    for seed in 3..200 {
        let (at, mut got) = (noise(8, seed), want.clone());
        for w in at.chunks(2) {
            let i = usize::from(u16::from_le_bytes([w[0], w[1]])) % n;
            got[i] ^= 0x80;
        }
        assert_eq!(
            asked(h, &want, &got, &runs),
            plain(&want, &got, &runs),
            "seed {seed}"
        );
    }
}

/// A read that fails ends the comparison with its word, and the next one works again. Runs out of
/// order or outside are refused before anything is read.
#[test]
fn a_failed_read_and_wrong_runs_are_errors() {
    let (runs, n) = runs();
    let want = noise(n, 4);
    for threads in [0, 3] {
        let h = Home::new(threads, SMALL);
        for bad in [0, SMALL, n / 2 / SMALL * SMALL] {
            let r = h.unlike(&want, &runs, |at, b| {
                b.copy_from_slice(&want[at..at + b.len()]);
                if at == bad {
                    Err("the read".into())
                } else {
                    Ok(())
                }
            });
            assert_eq!(r, Err("the read".into()), "at {bad}, {threads} threads");
            assert_eq!(
                asked(h, &want, &want, &runs),
                Unlike::default(),
                "the next one"
            );
        }
        let turned: Vec<Run> = runs.iter().rev().copied().collect();
        let far = [Run {
            at: n - 1,
            bytes: 2,
            counts: true,
        }];
        for wrong in [&turned[..], &far] {
            assert!(h
                .unlike(&want, wrong, |_, _| panic!("nothing is read"))
                .is_err());
        }
        assert_eq!(
            asked(h, &want, &want, &[]),
            Unlike::default(),
            "no run, nothing to compare"
        );
    }
}

/// **A comparison ends behind its last reader**, also behind one that is slow: the round's place in
/// pinned memory is written again after it. And it reads each byte up to the last run's end once.
#[test]
fn no_reader_is_left_behind_and_every_byte_is_read_once() {
    let (runs, n) = runs();
    let end = runs.last().map(|r| r.at + r.bytes).unwrap();
    let want = noise(n, 6);
    for threads in [1, 4, 40] {
        let (reads, ended) = (Mutex::new(vec![0u8; n]), AtomicUsize::new(0));
        let u = Home::new(threads, SMALL).unlike(&want, &runs, |at, b| {
            if at == SMALL {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            b.copy_from_slice(&want[at..at + b.len()]);
            reads.lock().unwrap()[at..at + b.len()]
                .iter_mut()
                .for_each(|x| *x += 1);
            ended.fetch_add(1, SeqCst);
            Ok(())
        });
        assert_eq!(u, Ok(Unlike::default()));
        assert_eq!(ended.load(SeqCst), end.div_ceil(SMALL), "{threads} threads");
        let reads = reads.into_inner().unwrap();
        assert!(reads[..end].iter().all(|x| *x == 1), "{threads} threads");
    }
}

/// **What a round left, whole**: the bytes as they lie there, and the reader's refusal as it is.
#[test]
fn a_whole_round_is_read_as_it_lies_there() {
    let want = noise(7 * SMALL + 5, 7);
    for threads in [1, 3] {
        let h = Home::new(threads, SMALL);
        let read = |at: usize, b: &mut [u8]| {
            b.copy_from_slice(&want[at..at + b.len()]);
            Ok(())
        };
        assert_eq!(h.whole(want.len(), read).unwrap(), want);
        let refused = |at: usize, _: &mut [u8]| {
            if at == 3 * SMALL {
                Err("no".into())
            } else {
                Ok(())
            }
        };
        assert_eq!(h.whole(want.len(), refused), Err("no".into()));
    }
}

/// **An odd round is told by its bytes**: how many differ on each run and where the first lies,
/// over the edges of the pieces, as a plain look tells it.
#[test]
fn an_odd_round_is_told_run_by_run() {
    let want = noise(20 * SMALL, 8);
    // One run of many pieces, one inside a piece, none, and one over an edge.
    let runs = [
        (3, 9 * SMALL + 1),
        (10 * SMALL, 5),
        (11 * SMALL, 0),
        (12 * SMALL - 2, 4),
    ];
    let plain = |got: &[u8]| -> Vec<(usize, Option<usize>)> {
        let one = |(at, n): &(usize, usize)| {
            let odd: Vec<usize> = (0..*n).filter(|i| want[at + i] != got[at + i]).collect();
            (odd.len(), odd.first().copied())
        };
        runs.iter().map(one).collect()
    };
    for threads in [1, 4] {
        let h = Home::new(threads, SMALL);
        let same = h.told([&want, &want], &runs).unwrap();
        assert_eq!(same, [(0, None); 4]);
        let mut all = want.clone();
        all.iter_mut().for_each(|b| *b ^= 1);
        assert_eq!(h.told([&want, &all], &runs).unwrap(), plain(&all));
        for i in 0..want.len() {
            let mut got = want.clone();
            got[i] ^= 0x10;
            // A second one behind it, so that the first is not the only one.
            got[(i + 3 * SMALL) % (20 * SMALL)] ^= 1;
            assert_eq!(
                h.told([&want, &got], &runs).unwrap(),
                plain(&got),
                "byte {i}"
            );
        }
        assert!(h.told([&want, &want[1..]], &[(0, want.len())]).is_err());
    }
}

/// **The numbers of all that a GPU keeps**: a changed byte changes its piece's number alone,
/// whichever it is, two neighbours that changed places are told, and two changes of one kind do not
/// cancel. Bytes that are no whole number of pieces are refused.
#[test]
fn each_piece_has_a_number_of_all_its_bytes() {
    // Pieces with a tail that is no whole word, larger and smaller than what a thread reads at
    // once.
    for one in [7, 40, 2 * SMALL + 13] {
        let kept = noise(9 * one, 9);
        for threads in [1, 4] {
            let h = Home::new(threads, SMALL);
            let of = |kept: &[u8]| {
                h.sums(kept.len(), one, |at, b| {
                    b.copy_from_slice(&kept[at..at + b.len()]);
                    Ok(())
                })
            };
            let plain = of(&kept).unwrap();
            assert_eq!(plain.len(), 9);
            for i in 0..kept.len() {
                let mut other = kept.clone();
                other[i] ^= 0x80;
                let odd: Vec<usize> = of(&other)
                    .unwrap()
                    .iter()
                    .zip(&plain)
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .map(|(p, _)| p)
                    .collect();
                assert_eq!(odd, [i / one], "byte {i} of pieces of {one}");
            }
            let mut turned = kept.clone();
            turned[..2 * one].rotate_left(one);
            let turned = of(&turned).unwrap();
            assert_eq!((turned[0], turned[1]), (plain[1], plain[0]));
            assert_ne!(plain[0], plain[1]);
            let mut twice = kept.clone();
            twice[0] ^= 1;
            twice[one - 1] ^= 1;
            assert_ne!(of(&twice).unwrap()[0], plain[0]);
            assert!(h
                .sums(9 * one - 1, one, |_, _| panic!("nothing is read"))
                .is_err());
            assert!(h.sums(0, 0, |_, _| panic!("nothing is read")).is_err());
        }
    }
}

/// **The places for planted faults**: one of each kind, none in a scratch buffer, one on the edge
/// of two pieces; and each is told, in its own run.
#[test]
fn each_planted_place_is_told_in_its_run() {
    let (runs, n) = runs();
    let kinds = ["K", "V", "a memory state"];
    let of = |i: usize| kinds.get(i % 4).map(|k| (*k).to_string());
    let p = plants(&runs, SMALL, of);
    let what: Vec<&str> = p.iter().map(|p| p.what.as_str()).collect();
    // The first two runs are too narrow for a planted fault, so the third's kind is named first.
    let ends = ["the end of a memory state", "the end of K", "the end of V"];
    assert_eq!(
        what,
        [
            &ends[..],
            &["the first bytes of the last run", "the edge of two pieces"]
        ]
        .concat()
    );
    let edge = p.last().unwrap().at + PLANTED / 2;
    assert_eq!(edge % SMALL, 0);
    let want = noise(n, 5);
    let h = Home::new(2, SMALL);
    for p in &p {
        let r = runs[p.run];
        assert!(
            r.counts && p.at >= r.at && p.at + PLANTED <= r.at + r.bytes,
            "{p:?}"
        );
        // Each half by itself: that on the edge has one in each piece.
        for half in [0, PLANTED / 2] {
            let mut got = want.clone();
            got[p.at + half..p.at + half + PLANTED / 2]
                .iter_mut()
                .for_each(|b| *b ^= 0xff);
            assert_eq!(
                asked(h, &want, &got, &runs),
                Unlike {
                    first: Some(p.at + half),
                    scratch: false
                },
                "{p:?}"
            );
        }
    }
    assert_eq!(
        plants(
            &[Run {
                at: 0,
                bytes: 7,
                counts: true
            }],
            PIECE,
            of
        ),
        [],
        "no run is wide enough"
    );
}

/// **No copy crosses from one allocation into the next**, though they lie side by side, as they do
/// on a card; inside one, neighbours go together, and each byte goes once, to the place on the host
/// where the comparison looks for it.
#[test]
fn neighbours_are_joined_inside_one_allocation_alone() {
    let (one, two) = (0x1000_0000u64, 0x1000_0000 + 4 * 1024);
    let at = [
        (one, 1024),
        (one + 1024, 1024),
        (one + 3 * 1024, 1024),
        (two, 1024),
        (two + 1024, 700),
        (two + 1724, 100),
    ];
    let begins = [one, two].into_iter().collect();
    let got = joined(&at, &begins);
    assert_eq!(
        got,
        [
            (one, 0, 2048),
            (one + 3072, 2048, 1024),
            (two, 3072, 1724),
            (two + 1724, 4864, 100)
        ]
    );
    for (gpu, _, n) in &got {
        assert!(
            (*gpu < two) == (*gpu + *n as u64 <= two),
            "{gpu:#x} and {n} bytes cross into the next allocation"
        );
    }
    assert_eq!(
        got.iter().map(|r| r.2).sum::<usize>(),
        at.iter().map(|a| a.1).sum::<usize>()
    );
    assert_eq!(
        joined(&at, &std::collections::HashSet::new()).len(),
        3,
        "without the edges the two are taken for one: the fault"
    );
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn sorted<'m>(list: &'m [u8], owners: &'m [u8], padded: &'m [u8]) -> Sorted<'m> {
    Sorted {
        list,
        owners,
        padded,
    }
}

/// Blocks of 4 places: owner 3 has two of them and five entries, owner 7 one and two, and the last
/// block is nobody's. 99 is a place without an entry.
#[test]
fn a_sorted_list_is_compared_by_the_entries_of_each_owner() {
    let (owners, padded) = (bytes(&[3, 3, 7, 7]), bytes(&[12]));
    let list = [
        10, 11, 12, 13, 14, 99, 99, 99, 20, 21, 99, 99, 99, 99, 99, 99,
    ];
    let told = |got: &[u32]| {
        let (list, got) = (bytes(&list), bytes(got));
        let of = |list| Sorted {
            list,
            owners: &owners,
            padded: &padded,
        };
        of(&list[..]).unlike(&of(&got[..])).unwrap()
    };
    assert_eq!(told(&list), None);
    // Another order inside an owner, over both of its blocks.
    assert_eq!(
        told(&[14, 12, 10, 99, 13, 99, 11, 99, 99, 21, 20, 99, 99, 99, 99, 99]),
        None
    );
    let changed = |changes: &[(usize, u32)]| {
        let mut l = list;
        changes.iter().for_each(|(i, w)| l[*i] = *w);
        told(&l)
    };
    assert_eq!(
        changed(&[(0, 20), (8, 10)]),
        Some((0, 6)),
        "an entry under another owner"
    );
    assert_eq!(
        changed(&[(1, 10)]),
        Some((1, 1)),
        "an entry twice, and another one missing"
    );
    assert_eq!(
        changed(&[(9, 99)]),
        Some((9, 1)),
        "an entry that is missing"
    );
    assert_eq!(changed(&[(11, 5)]), Some((8, 3)), "an entry of nobody");
    // After the places that have an owner each one counts where it stands, though the block's word
    // is 7 there, too.
    assert_eq!(changed(&[(14, 5)]), Some((14, 1)));
    let all = bytes(&list);
    assert_eq!(
        sorted(&all, &owners, &padded).to_plant(),
        Ok([Some((0, 8)), Some((0, 1))])
    );
    assert_eq!(
        sorted(&all, &bytes(&[3; 4]), &padded).to_plant(),
        Ok([None, Some((0, 1))]),
        "one owner alone"
    );
    let alone = bytes(&[10, 99, 99, 99, 20, 99, 99, 99]);
    assert_eq!(
        sorted(&alone, &bytes(&[3, 7]), &bytes(&[8])).to_plant(),
        Ok([Some((0, 4)), None]),
        "one entry each"
    );
    for (l, o, p) in [(48, 20, 4), (0, 0, 4), (13, 4, 4), (64, 16, 0)] {
        sorted(&vec![0; l], &vec![0; o], &vec![0; p])
            .by_owner()
            .unwrap_err();
    }
}

/// Two units of a drafter's pass, as their plan lays them: the experts sort a list, and before them
/// another unit writes its result over the storage of the list, of its owners and of its length.
#[test]
fn a_list_is_that_of_the_unit_that_is_given_all_three_buffers() {
    let buffers = [
        ("result", (100, 900)),
        ("order", (100, 500)),
        ("block_expert", (640, 40)),
        ("padded", (700, 4)),
    ];
    let buffers: Vec<(String, (u64, u64))> =
        buffers.iter().map(|b| (b.0.to_string(), b.1)).collect();
    let role = |name: &str, k: usize| name == ["order", "block_expert", "padded"][k];
    let of = |given: &[u64]| own_lists(&buffers, role, |b| given.contains(&b.0));
    assert_eq!(
        of(&[40, 100, 640, 700, 2000]),
        [[(100, 500), (640, 40), (700, 4)]],
        "the experts"
    );
    // The result begins where the list does, and no launch of that unit is given the other two.
    assert_eq!(of(&[100, 2000]), [[(0, 0); 3]; 0], "the unit before them");
    assert_eq!(
        of(&[100, 640]),
        [[(0, 0); 3]; 0],
        "a list whose length is not given"
    );
    // PLANTED: a rule by the storage that a unit writes takes the list for the other unit's too.
    let writes = (100, 900);
    let shared = own_lists(&buffers, role, |b| {
        b.0 < writes.0 + writes.1 && writes.0 < b.0 + b.1
    });
    assert_eq!(shared.len(), 1);
}

/// A round of `processors` with one map of each kind of `own`: those of `on` stored, each with the
/// address of its kind and the length that it names, the others as in `start`.
fn round(start: &[u8], own: &[Vec<u64>], on: &[(usize, usize, u32)]) -> Vec<u8> {
    let mut out = start.to_vec();
    for (processor, address, length) in on {
        for (kind, of) in own.iter().enumerate() {
            let map = &mut out[(processor * own.len() + kind) * 128..][..128];
            map[..64].fill(0x30 + u8::try_from(kind).unwrap());
            map[..8].copy_from_slice(&of[address % of.len()].to_le_bytes());
            map[36..40].copy_from_slice(&length.to_le_bytes());
        }
    }
    out
}

/// **Tensor maps by processor**: with others of them stored, by other layers' launches and for
/// other runs, two rounds are alike; and each byte of a stored map, changed in one round, is told
/// at its place, but for a length or an address that is another right one.
#[test]
fn tensor_maps_are_held_to_the_launches_and_every_other_byte_is_told() {
    for own in [
        vec![vec![0x7000_1000, 0x7000_2000]],
        vec![vec![0x7000_3000], vec![0x7000_4000]],
    ] {
        let ends = [16, 33, 50];
        let start = noise(5 * own.len() * 128, 7);
        let all = vec![true; 5 * own.len()];
        let maps = Maps {
            start: &start,
            from: 0,
            ends: &ends,
            own: &own,
            stays: &all,
        };
        maps.planted(&[17, 15]).unwrap();
        let one = round(&start, &own, &[(0, 0, 15), (3, 1, 32)]);
        let two = round(&start, &own, &[(1, 1, 49), (3, 0, 15), (4, 0, 32)]);
        assert_eq!(
            [maps.unlike([&one, &two]), maps.unlike([&two, &start])],
            [None, None]
        );
        assert_eq!(
            [maps.stored(&start), maps.stored(&one), maps.stored(&two)],
            [0, 2 * own.len(), 3 * own.len()]
        );
        for i in 0..two.len() {
            let mut wrong = two.clone();
            wrong[i] ^= 0x80;
            let map = i / 128 * 128;
            // A map that was as it started and is another now is taken for a stored one: it is told
            // by the first byte that no stored one has.
            let there = maps
                .unlike([&one, &wrong])
                .unwrap_or_else(|| panic!("byte {i} is not told"));
            let was_stored = two[map..map + 128] != start[map..map + 128];
            assert!(
                if was_stored && !(0..8).contains(&(i % 128)) && !(36..40).contains(&(i % 128)) {
                    there == i
                } else {
                    (map..map + 128).contains(&there)
                }
            );
        }
        // An address of no launch, and a length that is no run's end less 1.
        for (at, bytes) in [
            (0, 0x7000_5000u64.to_le_bytes().to_vec()),
            (36, 16u32.to_le_bytes().to_vec()),
        ] {
            let mut wrong = two.clone();
            wrong[own.len() * 128 + at..][..bytes.len()].copy_from_slice(&bytes);
            assert!(maps.unlike([&one, &wrong]).is_some());
        }
        assert_eq!(maps.unlike([&one, &two[1..]]), Some(0));
        // What the launches store of a kind beside the address and the length: the same in both
        // rounds, and nothing where no map is stored.
        let of: Vec<_> = (0..own.len())
            .map(|kind| Some(vec![0x30 + u8::try_from(kind).unwrap(); 64 - 8 - 4]))
            .collect();
        assert_eq!([maps.of_kinds(&one), maps.of_kinds(&two)], [of.clone(), of]);
        assert_eq!(maps.of_kinds(&start), vec![None; own.len()]);
        // Of a map that a later launch wrote over nothing is asked by this rule, and of the others
        // all as before.
        let mut stays = all.clone();
        stays[own.len()] = false;
        let some = Maps {
            stays: &stays,
            ..maps
        };
        let changed = |i: usize| {
            let mut wrong = two.clone();
            wrong[i] ^= 0x80;
            some.unlike([&one, &wrong])
        };
        assert_eq!(changed(own.len() * MAP + 8), None);
        assert!(changed(8).is_some() && changed(3 * own.len() * MAP + 8).is_some());
        assert_eq!(some.stored(&two), 3 * own.len() - 1);
        assert_eq!(
            Maps {
                stays: &stays[1..],
                ..maps
            }
            .unlike([&one, &two]),
            Some(0),
            "a list of other maps"
        );
    }
}

/// **Which maps stay after a step is shown by two marks**: a map that holds both was written by no
/// later launch, one that is the same in both rounds by one. A map written in part is named, and so
/// is a byte that a later launch made of the mark.
#[test]
fn a_map_stays_where_no_later_launch_writes() {
    let [mut one, mut two] = MARKS.map(|mark| vec![mark; 4 * MAP]);
    assert_eq!(staying([&one, &two]), Ok(vec![true; 4]));
    // A later launch's results over the second map, a mark's own byte among them.
    for left in [&mut one, &mut two] {
        left[MAP..2 * MAP].copy_from_slice(&noise(MAP, 3));
        left[MAP + 9] = MARKS[0];
    }
    assert_eq!(staying([&one, &two]), Ok(vec![true, false, true, true]));
    let why = |i: usize, bytes: [u8; 2]| {
        let (mut a, mut b) = (one.clone(), two.clone());
        (a[i], b[i]) = (bytes[0], bytes[1]);
        staying([&a, &b]).unwrap_err()
    };
    assert_eq!(
        why(3 * MAP + 7, [1, 1]),
        "map 3, byte 7: a later launch wrote a part of the map alone"
    );
    assert!(why(3 * MAP + 7, [1, 2])
        .starts_with("map 3, byte 7: a later launch left 1 over one mark and 2 over another"));
    assert!(why(MAP + 5, [1, 2]).starts_with("map 1, byte 5: a later launch left 1 over one mark"));
    assert!(
        why(MAP + 5, MARKS).contains("map 1, byte 5: a later launch wrote a part"),
        "a byte of it that nobody wrote"
    );
    assert!(staying([&one, &two[1..]]).is_err());
}

/// **Maps are due where a run ends inside a block of 64 rows, and nowhere else**: the ends of the
/// prompts that were compared on H100s, where those that fill their blocks left no map and the
/// others one for each of 124 or 132 processors.
#[test]
fn maps_are_due_where_a_run_ends_inside_a_block() {
    let runs = |rows: u32| (1..=32).map(|r| r * rows).collect::<Vec<u32>>();
    let due = |ends: &[u32]| {
        Maps {
            start: &[],
            from: 0,
            ends,
            own: &[],
            stays: &[],
        }
        .is_due()
    };
    assert_eq!([due(&[512]), due(&[2048]), due(&runs(64))], [false; 3]);
    assert_eq!(
        [
            due(&[511]),
            due(&[2045]),
            due(&runs(12)),
            due(&runs(16)),
            due(&[63, 125])
        ],
        [true; 5]
    );
    // A run that ends at a multiple of 64 of the step, and not of its own rows.
    assert!(due(&[32, 64]) && !due(&[64, 192]));
    // The end of the last run's own block, wherever that lies in the step, and one block more where
    // the run fills it: always after the last end.
    let far = |ends: &[u32]| {
        Maps {
            start: &[],
            from: 0,
            ends,
            own: &[],
            stays: &[],
        }
        .too_far()
    };
    assert_eq!(
        [
            far(&[30]),
            far(&[64]),
            far(&[64, 192]),
            far(&[30, 512]),
            far(&[32, 64])
        ],
        [64, 128, 256, 542, 96].map(Some)
    );
    assert_eq!(far(&[]), None);
    // Runs that begin behind requests which the rule leaves out: their own rows count, and not
    // those before them.
    fn behind(from: u32, ends: &[u32]) -> Maps<'_> {
        Maps {
            start: &[],
            from,
            ends,
            own: &[],
            stays: &[],
        }
    }
    assert!(
        !behind(4, &[68, 196]).is_due()
            && behind(4, &[64]).is_due()
            && behind(0, &[68, 196]).is_due()
    );
    assert_eq!(
        [behind(4, &[68]).too_far(), behind(4, &[64]).too_far()],
        [Some(132), Some(68)]
    );
}

/// **A wrong graph is told by one odd round, and a planted fault that is missed once ends the
/// size**: with four rounds of a fault as with forty.
#[test]
fn a_line_is_refused_for_one_odd_round_or_one_missed_fault() {
    let (fault, graph) = ((true, true), (false, false));
    assert!(is_as_due(fault, (4, 4), 4) && is_as_due(graph, (0, 400), 400));
    assert!(
        !is_as_due(fault, (3, 4), 4),
        "a fault that one round missed"
    );
    assert!(!is_as_due(fault, (0, 4), 4), "a fault that nobody saw");
    assert!(
        !is_as_due(fault, (2, 2), 4),
        "a line of faults that was cut"
    );
    assert!(!is_as_due(graph, (1, 400), 400), "one odd round of a graph");
    assert!(
        !is_as_due(graph, (0, 299), 300),
        "a line of the graph that was cut"
    );
    // Where no kernel runs a fault in a launch cannot show; its rounds are still counted.
    assert!(is_as_due((true, false), (0, 4), 4) && !is_as_due((true, false), (0, 3), 4));
}

/// **A planted write that brings what stands there is refused as blind**, as a card showed it: a
/// step wrote the first token's row of each request, and the misdirected write put it into pages
/// that held the same token's row already.
#[test]
fn a_planted_write_of_the_same_bytes_is_refused() {
    // Eight places a row, two rows: the step writes the first one.
    let (before, after) = ([0xaa; 16], [[7; 8], [0xaa; 8]].concat());
    let blind = write_is_seen(&before, &after, &[[7; 8], [9; 8]].concat()).unwrap_err();
    assert!(blind.contains("blind"), "{blind}");
    assert!(write_is_seen(&before, &after, &[5; 16]).is_ok());
    // One other byte among those that it writes is enough; one beside them is none.
    let mut there = after.clone();
    there[3] = 8;
    assert!(write_is_seen(&before, &after, &there).is_ok());
    // A step that writes nothing there plants nothing.
    assert!(
        write_is_seen(&before, &before, &[5; 16]).is_err()
            && write_is_seen(&before, &after, &[5; 8]).is_err()
    );
}

/// The sizes whose graphs are held to the pages of others are those that the run names, and a name
/// of no size is refused.
#[test]
fn the_look_at_others_is_asked_by_name() {
    let asked: Vec<String> = ["prompt32", "decode1"].map(str::to_string).to_vec();
    assert_eq!(others_named("", &asked).unwrap(), Vec::<String>::new());
    assert_eq!(others_named("all", &asked).unwrap(), asked);
    assert_eq!(others_named("decode1", &asked).unwrap(), asked[1..]);
    assert!(others_named("decode1,decode3", &asked).is_err());
}

/// **A table that lists rows is kept from the other set where that set has fewer of them**, alone
/// and in the pair with its starts: only a shorter list takes rows away, so only that can be seen.
#[test]
fn a_list_of_rows_is_kept_where_the_other_set_has_fewer() {
    for (name, table) in [
        ("Shared(\"listed.1\")", Some("Shared(\"listed.1\")")),
        ("starts.1+listed.1", Some("Shared(\"listed.1\")")),
        ("Shared(\"listed\")", Some("Shared(\"listed\")")),
        ("starts+listed", Some("Shared(\"listed\")")),
        ("starts+lens", None),
        ("Shared(\"starts.1\")", None),
        ("Shared(\"lens\")", None),
        ("Value(3, 0)", None),
    ] {
        assert_eq!(listed_in(name).as_deref(), table, "{name}");
    }
    // One request, and the first set the longer: only there are rows taken away.
    assert_eq!(seen_in([&[40], &[37]]), 0);
    assert_eq!(seen_in([&[37], &[40]]), 1);
    // Several, some longer and some shorter: one that is shorter is enough.
    assert_eq!(seen_in([&[40, 20], &[37, 23]]), 1);
    assert_eq!(seen_in([&[40, 23], &[37, 23]]), 0);
    assert_eq!(
        seen_in([&[40], &[40]]),
        1,
        "where nothing can be seen the control says so in its line"
    );
}

/// **A step that brings no word home is right only where nobody waits for one**: a drafter's first
/// pass alone.
#[test]
fn a_step_without_words_is_right_for_a_first_pass_alone() {
    assert!(words_are(None, &[], true));
    assert!(
        !words_are(None, &[], false),
        "a step of the model gives words"
    );
    assert!(
        !words_are(None, &[(0, 7)], true),
        "a word was heard and none came home"
    );
    for of_passes in [false, true] {
        assert!(words_are(Some(&[5, 7]), &[(1, 7)], of_passes));
        assert!(
            !words_are(Some(&[5, 7]), &[(1, 6)], of_passes),
            "another word"
        );
        assert!(
            !words_are(Some(&[5, 7]), &[(2, 7)], of_passes),
            "no such place"
        );
    }
}

/// **A GPU that recorded a planted graph alone is told by the numbers**: each of its sums waits for
/// the others' of the same place, and they never make it.
#[test]
fn a_gpu_that_recorded_alone_is_told() {
    assert!(
        recorded_alike(&[]).is_ok()
            && recorded_alike(&[7]).is_ok()
            && recorded_alike(&[8, 8, 8, 8]).is_ok()
    );
    for alone in [[129, 121, 121, 121], [121, 121, 121, 129], [8, 8, 0, 8]] {
        let why = recorded_alike(&alone).unwrap_err();
        assert!(why.contains(&format!("{alone:?}")), "{why}");
    }
}

#[test]
fn a_pointer_is_moved_by_a_row_or_by_what_has_room() {
    assert_eq!(moved_by(16_385, 8192), Some(8192));
    // Twice a row to the very end has no room: the kernel would read the storage's last byte and
    // on.
    assert_eq!(moved_by(16_384, 8192), Some(4096));
    assert_eq!(moved_by(1025, 8192), Some(512));
    assert_eq!(moved_by(513, 8192), Some(256));
    assert_eq!(
        [moved_by(512, 8192), moved_by(0, 8192), moved_by(512, 256)],
        [None; 3]
    );
    assert_eq!(moved_by(513, 256), Some(256));
}
