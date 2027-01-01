//! **What a driver without hardware asks of an execution's arguments** ([`arguments_refusal`]). The
//! tests have several such drivers, and each asks this one. The TPU's driver has its own
//! comparison, which is checked (`std/backends/pjrt/src/objects/checks.rs`). No server links this
//! crate.
#![forbid(unsafe_code)]

use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, ProgramArgument, ProgramSignature,
};

/// **Why `given` are not the arguments of a program of `signature` on `chips` chips**, if they are
/// not: `type_of` says what an array is and on which chip it lies. Every driver asks it before it
/// hands anything to the library.
pub fn arguments_refusal<A>(
    signature: &ProgramSignature,
    chips: usize,
    given: &[ChipArguments<'_, A>],
    type_of: impl Fn(&A) -> (usize, ArrayType),
) -> Option<String> {
    if given.len() != chips {
        return Some(format!(
            "arguments for {} chips, and the program runs on {chips}",
            given.len()
        ));
    }
    for (chip, own) in given.iter().enumerate() {
        if own.arguments.len() != signature.inputs.len() {
            return Some(format!(
                "chip {chip} was given {} arguments, and the program takes {}",
                own.arguments.len(),
                signature.inputs.len()
            ));
        }
        for (at, (argument, takes)) in own.arguments.iter().zip(&signature.inputs).enumerate() {
            let (array, donated) = match argument {
                ProgramArgument::Donated(array) => (array, true),
                ProgramArgument::Borrowed(array) => (*array, false),
            };
            let (lies_on, of) = type_of(array);
            if donated != takes.donated {
                let (was, is) = if donated {
                    ("donated", "only reads it")
                } else {
                    ("lent", "takes it for good")
                };
                return Some(format!(
                    "argument {at} of chip {chip} was {was}, and the program {is}"
                ));
            }
            if lies_on != chip {
                return Some(format!(
                    "argument {at} of chip {chip} lies on chip {lies_on}"
                ));
            }
            if of != takes.of {
                return Some(format!(
                    "argument {at} of chip {chip} is {of:?}, and the program takes {:?}",
                    takes.of
                ));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_backend_compiled_driver::arrays::{Element, ProgramParameter};

    const I: Element = Element::I32;

    fn of(n: u64) -> ArrayType {
        ArrayType {
            element: I,
            dims: vec![n],
        }
    }

    fn signature() -> ProgramSignature {
        let take = |n, donated| ProgramParameter { of: of(n), donated };
        ProgramSignature {
            inputs: vec![take(4, true), take(2, false)],
            outputs: vec![of(4)],
        }
    }

    /// An array of the tests: its chip and its length.
    type Made = (usize, u64);

    fn asked(given: Vec<Vec<ProgramArgument<'_, Made>>>) -> Option<String> {
        let given: Vec<_> = given
            .into_iter()
            .map(|arguments| ChipArguments { arguments })
            .collect();
        arguments_refusal(&signature(), 2, &given, |a| (a.0, of(a.1)))
    }

    use ProgramArgument::{Borrowed, Donated};

    #[test]
    fn the_programs_own_arguments_pass() {
        let right = vec![
            vec![Donated((0, 4)), Borrowed(&(0, 2))],
            vec![Donated((1, 4)), Borrowed(&(1, 2))],
        ];
        assert_eq!(asked(right), None);
    }

    /// Each fault alone, by its own words.
    #[test]
    fn each_other_argument_is_refused_by_its_reason() {
        let second = || vec![Donated((1, 4)), Borrowed(&(1, 2))];
        let cases = [
            (vec![second()], "arguments for 1 chips"),
            (
                vec![vec![Donated((0, 4))], second()],
                "was given 1 arguments",
            ),
            (
                vec![vec![Borrowed(&(0, 4)), Borrowed(&(0, 2))], second()],
                "argument 0 of chip 0 was lent, and the program takes it for good",
            ),
            (
                vec![vec![Donated((0, 4)), Donated((0, 2))], second()],
                "argument 1 of chip 0 was donated, and the program only reads it",
            ),
            (
                vec![vec![Donated((1, 4)), Borrowed(&(0, 2))], second()],
                "argument 0 of chip 0 lies on chip 1",
            ),
            (
                vec![vec![Donated((0, 4)), Borrowed(&(0, 3))], second()],
                "argument 1 of chip 0 is",
            ),
        ];
        for (given, why) in cases {
            let said = asked(given).expect("a refusal");
            assert!(said.contains(why), "{said}");
        }
    }
}
