//! The chats with pictures by themselves, before a server is asked: there are such chats, and other
//! pictures give other words.
use coral_tpu_sim::picture_chats::{each_was_read_before_the_next, PictureChat, PictureRun};
use coral_tpu_sim::pictures::Said;

#[test]
fn there_are_chats_whose_words_hang_on_their_pictures() {
    for (first, shape) in [
        (1, &[5, 6][..]),
        (400, &[0, 9]),
        (800, &[30, 4]),
        (1200, &[3, 4, 5]),
    ] {
        let chat = PictureChat::found(first, shape, 6);
        assert_eq!((chat.pictures(), chat.words.len()), (shape.len() - 1, 6));
        let other = chat.with_other_pictures();
        assert_ne!(chat.words, other.words);
        let words = |c: &PictureChat| -> Vec<Vec<u32>> {
            let of = c.said.iter().filter_map(|s| match s {
                Said::Words(w) => Some(w.clone()),
                Said::Picture(_) => None,
            });
            of.collect()
        };
        assert_eq!(words(&chat), words(&other), "the pictures alone differ");
    }
}

/// The rule of the order takes what is right and refuses each of the wrong ones.
#[test]
fn the_order_of_the_runs_is_held() {
    use PictureRun::{Encodes as E, Reads as R};
    each_was_read_before_the_next(&[E, R, R, E, R], 2);
    let wrong = [
        (&[E, E, R][..], 2),
        (&[E, R], 2),
        (&[R, E, R], 1),
        (&[E, R, E], 2),
        (&[E, R, E, R], 1),
    ];
    for (runs, pictures) in wrong {
        let held = std::panic::catch_unwind(|| each_was_read_before_the_next(runs, pictures));
        assert!(held.is_err(), "{runs:?}");
    }
}
