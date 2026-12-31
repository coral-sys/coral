//! **The reference graph against the published code at the published window of 1,024 tokens and the
//! published order of layers** (the REF trust row): a Gemma 3 of small widths with seven layers, of
//! which the sixth sees every place. `tests/hardware/bench/reference/tiny_reference.py` asked the
//! authors' own class; here the graph is walked in 64 bits ([`by_graph`]). The prompts are the
//! beginnings of one text of 3,000 tokens, of 700, 1,023, 1,024, 1,025 and 3,000, so one walk over
//! the text answers them all.
//!
//! The logits are compared and not the tokens: a window one place too long or too short changes
//! next to no token. What it does not show: the sizes of the 27B, and the operators themselves.
use crate::graph::{by_graph, share, small, NEAR};
use coral_model_gemma3::config::Gemma3Config;
use coral_model_gemma3::graph::Gemma3Model;
use coral_test_plans::authors::published::gemma3_window;

/// The lengths of the prompts.
const PROMPTS: [usize; 5] = [700, 1023, 1024, 1025, 3000];

#[test]
fn the_graph_gives_the_published_logits_on_both_sides_of_the_published_window() {
    let (text, cases) = gemma3_window().expect("the published answers");
    let (c, weights) = small(&text);
    assert_eq!(
        (c.window, c.full_attention_interval, c.layers),
        (1024, 6, 7)
    );
    assert_eq!(
        cases.iter().map(|x| x.prompt.len()).collect::<Vec<_>>(),
        PROMPTS
    );
    let whole = &cases[4].prompt;
    assert!(
        cases.iter().all(|x| whole.starts_with(&x.prompt)),
        "the prompts are the beginnings of one text"
    );
    let rows = by_graph(&Gemma3Model::new(c).expect("a graph"), &weights, whole);
    for case in &cases {
        let row = &rows[case.prompt.len() - 1];
        let off = share(row, &case.last);
        println!(
            "{} words: the logits are off by {off:.1e}",
            case.prompt.len()
        );
        assert!(off < NEAR, "{} words: {off}", case.prompt.len());
        let best = (0..row.len())
            .max_by(|a, b| row[*a].total_cmp(&row[*b]))
            .expect("a word");
        assert_eq!(
            [best as u32],
            case.tokens[..],
            "{} words",
            case.prompt.len()
        );
    }
}

/// A setting changed.
type Fault = fn(&mut Gemma3Config);

/// Planted: a window one place shorter, one place longer, and each fifth layer in the place of each
/// sixth. By 1,025 tokens, one more than the window, each moves the logits. By 1,024 the longer one
/// still moves nothing, as it must.
#[test]
fn a_window_of_another_length_and_another_order_of_layers_are_seen() {
    let (text, cases) = gemma3_window().expect("the published answers");
    let (c, weights) = small(&text);
    let [at_window, after] = [&cases[2], &cases[3]];
    let faults: [(&str, Fault); 3] = [
        ("a window one place shorter", |c| c.window = 1023),
        ("a window one place longer", |c| c.window = 1025),
        ("each fifth layer sees every place", |c| {
            c.full_attention_interval = 5
        }),
    ];
    for (what, fault) in faults {
        let mut wrong = c.clone();
        fault(&mut wrong);
        let longer = wrong.window > c.window;
        let rows = by_graph(
            &Gemma3Model::new(wrong).expect("a graph"),
            &weights,
            &after.prompt,
        );
        let [within, over] = [at_window, after].map(|x| share(&rows[x.prompt.len() - 1], &x.last));
        println!("PLANTED {what}: the logits of 1,024 words are off by {within:.1e}, of 1,025 by {over:.1e}");
        assert!(over > 10.0 * NEAR, "{what}: {over}");
        assert_eq!(within < NEAR, longer, "{what}: {within}");
    }
}
