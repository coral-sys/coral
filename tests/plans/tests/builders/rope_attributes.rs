//! The rotary table's plain check of its nine words (`coral_plan_schema::rope::angle_words`) and
//! the operator's own (`coral_op_dense::angles::angle_words`) give one answer. So do the two checks
//! of YaRN's seven words.
use coral_op_dense::angles::{angle_words as checked, yarn_words as yarn_checked};
use coral_plan_schema::rope::{angle_words as plain, yarn_words as yarn_plain};

/// Positions, head size, theta, whether stretched, factor, low, high, original context, format.
const SERVED: [u64; 9] = [131_072, 128, 500_000, 1, 8, 1, 4, 8192, 0];
const PLAIN: [u64; 9] = [16, 8, 10_000, 0, 0, 0, 0, 0, 1];

#[test]
fn good_words_and_one_wrong_value_in_each_place() {
    for good in [SERVED, PLAIN] {
        assert!(plain(&good) && checked(&good), "{good:?}");
    }
    // One wrong value for each place, in the order of the words. A low bound of 4 is not below the
    // high one, 4.
    for (place, wrong) in [0, 7, 0, 2, 0, 4, 1, 0, 2].into_iter().enumerate() {
        let mut words = SERVED;
        words[place] = wrong;
        assert!(!plain(&words) && !checked(&words), "{words:?}");
    }
    for words in [&SERVED[..8], &[&SERVED[..], &[0]].concat()] {
        assert!(!plain(words) && !checked(words), "{} words", words.len());
    }
}

/// Every small value in every place, alone and in pairs: accepted and refused words alike.
#[test]
fn the_two_agree_on_every_small_change() {
    let mut accepted = 0;
    for start in [SERVED, PLAIN] {
        for (a, b) in (0..9).flat_map(|a| (a..9).map(move |b| (a, b))) {
            for (x, y) in (0..6).flat_map(|x| (0..6).map(move |y| (x, y))) {
                let mut words = start;
                words[a] = x;
                words[b] = y;
                assert_eq!(plain(&words), checked(&words), "{words:?}");
                accepted += usize::from(plain(&words));
            }
        }
    }
    assert!(accepted > 100, "only {accepted} accepted");
}

/// YaRN's words of DeepSeek-V2-Lite: head size, theta, factor, fast, slow, original context,
/// format.
const YARN: [u64; 7] = [64, 10_000, 40, 32, 1, 4096, 1];

/// One wrong value in each place is refused by both, and every small value in every two places has
/// one answer.
#[test]
fn the_two_yarn_checks_agree() {
    assert!(yarn_plain(&YARN) && yarn_checked(&YARN));
    for (place, wrong) in [63, 1, 0, 1, 32, 0, 2].into_iter().enumerate() {
        let mut words = YARN;
        words[place] = wrong;
        assert!(!yarn_plain(&words) && !yarn_checked(&words), "{words:?}");
    }
    for words in [&YARN[..6], &[&YARN[..], &[0]].concat()] {
        assert!(
            !yarn_plain(words) && !yarn_checked(words),
            "{} words",
            words.len()
        );
    }
    let mut accepted = 0;
    for (a, b) in (0..7).flat_map(|a| (a..7).map(move |b| (a, b))) {
        for (x, y) in (0..6).flat_map(|x| (0..6).map(move |y| (x, y))) {
            let mut words = YARN;
            words[a] = x;
            words[b] = y;
            assert_eq!(yarn_plain(&words), yarn_checked(&words), "{words:?}");
            accepted += usize::from(yarn_plain(&words));
        }
    }
    assert!(accepted > 100, "only {accepted} accepted");
}
