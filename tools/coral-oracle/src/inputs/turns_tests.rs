use crate::inputs::shown::{all_shown, Made};
use crate::inputs::{of, PortNumbers};
use crate::judge::stored::Elem;

/// The frequencies of a head of 64 numbers, as 32 bits hold them.
fn frequencies() -> Vec<f64> {
    (0..32)
        .map(|i| Elem::F32.round(10_000_000f64.powf(-f64::from(i) / 32.0)))
        .collect()
}

fn angles(id: &'static str, largest: u64) -> Made {
    let ports = vec![(Elem::I32, None), (Elem::F32, Some(frequencies()))];
    Made {
        id,
        words: vec![1, 32, 0],
        ports,
        out: Elem::Bf16,
        largest: Some(largest),
    }
}

#[test]
fn each_mistake_of_a_turn_is_refused() {
    for id in ["coral/turn-cos", "coral/turn-sin"] {
        all_shown(&angles(id, 262_143), &[]);
    }
    let ports = || vec![(Elem::Bf16, None), (Elem::F32, None), (Elem::F32, None)];
    for id in ["coral/rotate-pairs", "coral/rotate"] {
        all_shown(
            &Made {
                id,
                words: vec![1, 16, 64, 0],
                ports: ports(),
                out: Elem::Bf16,
                largest: None,
            },
            &[],
        );
    }
}

/// The last position is what the facts allow, and one that 16 bits cannot hold is there wherever
/// they allow one.
#[test]
fn a_position_past_16_bits_is_there_where_the_facts_allow_one() {
    let positions = |largest| {
        let unit = angles("coral/turn-cos", largest);
        let sets = of(unit.id, &unit.words, &unit).expect("rows");
        let first = |port: &PortNumbers| {
            if let PortNumbers::Of(x) = port {
                x[0]
            } else {
                f64::NAN
            }
        };
        sets[0]
            .cases
            .iter()
            .map(|r| first(&r.items[0][0]))
            .collect::<Vec<_>>()
    };
    assert_eq!(positions(262_143), [0.0, 1.0, 70_000.0, 262_143.0]);
    assert_eq!(positions(4_095), [0.0, 1.0, 4_095.0]);
}
