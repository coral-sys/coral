//! The names of a struct's fields, and the waves of vLLM's rule.
use super::*;
use crate::contract::{null, slot};

fn names(all: Vec<NamedSlot>) -> Vec<String> {
    by_parameter(all)
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

#[test]
fn a_field_has_the_path_that_the_table_of_builds_has() {
    let inner = || fields(vec![slot("rank", 1usize), slot("0", null())]);
    let all = vec![
        slot("rows", 8usize),
        slot(
            "params",
            fields(vec![slot("0", inner()), slot("size", 3usize)]),
        ),
        slot("last", null()),
    ];
    let want = ["rows", "params.0.rank", "params.0.0", "params.size", "last"];
    assert_eq!(names(all), want);
    assert_eq!(
        names(vec![slot("params", fields(vec![]))]),
        Vec::<String>::new()
    );
}

/// vLLM's rule, as its code has it.
fn waves(outputs: usize, each: usize, most: usize) -> usize {
    let passes = |w: usize| outputs.div_ceil(each * w);
    let from = if most > 12 { most - 12 } else { 1 };
    (from..most)
        .find(|w| passes(*w) == passes(most))
        .unwrap_or(most)
}

#[test]
fn mindiv_is_the_fewest_waves() {
    for outputs in (0..9000).step_by(7) {
        for (each, most) in [(104, 16), (104, 8), (1, 1), (3, 13)] {
            let got = mindiv(outputs, each, most).size();
            assert_eq!(
                got,
                Some(waves(outputs, each, most)),
                "{outputs} {each} {most}"
            );
        }
    }
    let none = mindiv(8usize, 0usize, 16usize);
    assert!(none.size().is_none() || none.why().is_some());
}

#[test]
fn a_constant_is_said_as_a_number_or_as_the_manifests_word() {
    assert!(matches!(stated("K", 8usize), StatedWord::Number("K", 8)));
    assert!(matches!(
        stated("K", add(4usize, 4usize)),
        StatedWord::Number("K", 8)
    ));
    assert!(matches!(
        stated("act", "silu"),
        StatedWord::Text("act", "silu")
    ));
    // `-1` is no number of a build: a text spells it `"-1"`.
    assert!(matches!(
        stated("K", sub(3usize, 4usize)),
        StatedWord::Refused("K")
    ));
    assert!(matches!(stated("K", -1), StatedWord::Refused("K")));
}
