use super::*;
use crate::judge::stored::e4m3_bits;

/// Each of the 127 codes is found again by its number, and nothing between two codes is one.
#[test]
fn a_code_is_found_by_its_number() {
    for c in 0..=TOP_CODE {
        let x = f64::from(e4m3_val(c));
        assert_eq!((code_of(x), e4m3_bits(x as f32)), (Some(c), c));
        let next = f64::from(e4m3_val((c + 1).min(TOP_CODE)));
        assert!(c == TOP_CODE || code_of((x + next) / 2.0).is_none(), "{c}");
        assert_eq!(
            [signed(x), signed(-x)],
            [f64::from(c), f64::from(c) - 128.0]
        );
        assert_eq!(below(-x), -f64::from(e4m3_val(c.saturating_sub(1))));
    }
    assert_eq!(
        [
            code_of(480.0),
            code_of(512.0),
            code_of(1.0 / 1024.0),
            code_of(f64::NAN)
        ],
        [None; 4]
    );
}

/// The scale of a block whose largest code is 448, as a file has it, and none where the numbers
/// have no common one.
#[test]
fn the_scale_of_a_block_is_worked_out() {
    for s in [1.0f32, 0.37, 3.1e-4, 5.0e6] {
        let all: Vec<f64> = (0..=TOP_CODE)
            .map(|c| f64::from(e4m3_val(c)) * f64::from(s))
            .collect();
        assert_eq!(scale_of(all.iter()), Some(f64::from(s)));
    }
    assert_eq!(scale_of([0.0, -0.0].iter()), None);
    assert_eq!(scale_of([448.0, 1.03].iter()), None);
}

/// **The rounding here is the operator's, but for what a mistake changes**: with its own scale and
/// the nearest codes it is a right one in every row that is made for it, zeros and numbers below
/// the least scale among them. So a refusal of a mistake is for the mistake.
#[test]
fn the_rounding_without_a_mistake_is_right() {
    use crate::inputs::{self, PortNumbers, Unit};
    use crate::mistakes::Operands;
    use crate::oracle::{one_tensor, quant::accepted, Term};
    struct Nothing;
    impl Unit for Nothing {
        fn request(&self, item: usize) -> usize {
            item
        }

        fn weight(&self, _: usize, _: usize, _: usize) -> Option<Vec<f64>> {
            None
        }
        fn largest(&self, _: usize) -> Option<u64> {
            None
        }
        fn items(&self) -> usize {
            1
        }
        fn members(&self, _: usize, _: usize) -> usize {
            1
        }
    }
    for form in [0, 1, 2] {
        let words = [2, 512, 128, form];
        let q = Quant::from_attributes(&words).expect("words");
        for row in inputs::of("coral/quant-fp8-e4m3", &words, &Nothing)
            .expect("rows")
            .iter()
            .flat_map(|s| &s.cases)
        {
            let PortNumbers::Of(x) = &row.items[0][0] else {
                panic!("{}", row.name)
            };
            let all = [Operands(vec![one_tensor(x)])];
            let items = Items::new(&all, &[0], 0, &[]).expect("an item");
            let y = rounded(q, &items, &own, Codes::Nearest).expect("a rounding");
            assert_eq!(
                accepted(
                    q,
                    Term {
                        values: x,
                        bounds: &[]
                    },
                    &y
                ),
                Ok(()),
                "{}, form {form}",
                row.name
            );
        }
    }
}
