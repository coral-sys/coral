//! How the comparison of captured graphs deals a step's draft tokens to its requests
//! (`graph_order/dealt.rs`), over every size that a served plan of draft tokens alone could have.
#[path = "graph_order/dealt.rs"]
mod dealt;
use dealt::tries;

/// At which row each request of the step starts, by the draft tokens of those before it.
fn starts(of: &[usize]) -> Vec<usize> {
    of.iter()
        .scan(0, |at, d| {
            let own = *at;
            *at += d + 1;
            Some(own)
        })
        .collect()
}

/// **No step takes more rows than its plan has, and set 0 takes all that its requests can fill**: a
/// session refuses a step of more. Every request but the first starts at another row in the two
/// sets, so a graph that kept one set's starts is seen. The plan of two requests with 8 rows and up
/// to seven draft tokens is the one that the server refused when each request had seven.
#[test]
fn a_step_of_draft_tokens_fits_its_plan() {
    for n in 1..=32 {
        for most in 1..=11 {
            for rows in n + 1..=n * (most + 1) + 3 {
                let [zero, one] = [0, 1].map(|x| tries(x, n, rows, most));
                let what = format!("{n} requests, {rows} rows, up to {most}: {zero:?} and {one:?}");
                assert_eq!((zero.len(), one.len()), (n, n), "{what}");
                assert!(zero.iter().chain(&one).all(|d| *d <= most), "{what}");
                assert_eq!(
                    n + zero.iter().sum::<usize>(),
                    rows.min(n * (most + 1)),
                    "{what}"
                );
                assert!(n + one.iter().sum::<usize>() <= rows, "{what}");
                let same = starts(&zero)
                    .iter()
                    .zip(starts(&one))
                    .skip(1)
                    .any(|(a, b)| *a == b);
                assert!(!same || rows < 2 * n, "{what}");
            }
        }
    }
    assert_eq!(tries(0, 2, 8, 7), [6, 0]);
    assert_eq!(tries(0, 4, 16, 3), [3, 3, 3, 3]);
    assert_eq!(tries(1, 4, 16, 3), [2, 1, 0, 3]);
}
