//! **A prompt cut inside a page.** The made-up session shares a page once all its tokens ran, by
//! the text up to its end, as the engine does. [`serve`] holds every answer against the text that
//! its request has to get.
use super::*;

/// What a load did where prompts are cut behind a multiple of `grain` tokens: its batches, how many
/// tokens of each request came from the cache, and the pieces that began inside a page.
fn played(grain: u32, depth: usize) -> (usize, Vec<u32>, usize) {
    let mut h = Made {
        grain,
        depth,
        ..Made::new(400)
    };
    let mut scheduler = h.scheduler_for(8);
    let long = |from| tokens(from, 45);
    let mut comes = vec![
        // Three that write all the time, so that a step has an odd number of rows left.
        (0, tokens(100, 5), 50),
        (0, tokens(200, 5), 50),
        (0, tokens(300, 5), 50),
        (1, long(1_000), 2),
        (1, long(2_000), 2),
        (1, long(3_000), 2),
        (2, long(4_000), 2),
    ];
    // The same beginnings again, once the first ones are through: 41 tokens of one, 22 of another.
    let again = |from, n| [tokens(from, n), tokens(9_000 + from, 6)].concat();
    comes.push((30, again(1_000, 41), 3));
    comes.push((31, again(3_000, 22), 3));
    let who = serve(&mut h, &mut scheduler, &comes);
    let found = who.iter().map(|q| h.found.get(q).map_or(0, |f| f.0));
    let inside = |(_, from, _): &&(u64, usize, usize)| !from.is_multiple_of(PAGE);
    (
        h.went.len(),
        found.collect(),
        h.pieces.iter().filter(inside).count(),
    )
}

/// **The words are the same wherever a prompt is cut, and a beginning is found again as far as
/// before.** Only the cuts inside a page fill the rows that the writers leave, so no batch more is
/// needed for them, and a page's end as the only place needs some.
#[test]
fn a_cut_inside_a_page_changes_no_word_and_no_beginning() {
    for depth in [1, 2] {
        let (batches, found, inside) = played(PAGE as u32, depth);
        assert_eq!(inside, 0, "pages alone");
        assert_eq!(found[7..], [40, 20], "whole pages of what is alike");
        for grain in [1, 2, 3, 5] {
            let of = played(grain, depth);
            assert_eq!(of.1, found, "cut at {grain}, {depth} under way");
            assert!(of.2 > 0, "no cut at {grain} was inside a page");
            assert!(of.0 <= batches, "{} batches, not {batches}", of.0);
        }
    }
}
