use crate::inputs::shown::all_shown;
use crate::oracle::rounded_experts::tests::made;

/// Each mistake is refused in the rows that are there for it, in a card's form of the weights and
/// in the checkpoint's, with the product beside the experts and without.
#[test]
fn each_mistake_of_the_experts_is_refused() {
    let words = |form| [8, 2, 256, 128, 10, 1, 128, 33, 32, 2, 4, 0, form, 117, 128];
    for form in [0, 1] {
        all_shown(&made(&words(form)), &[]);
        all_shown(&made(&words(form)[..14]), &[]);
    }
}
