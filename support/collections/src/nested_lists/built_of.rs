//! A [`NestedLists`] as a ghost value, from its lists, for a proof that has to name one.
use super::*;

verus! {

/// The list that has these lists.
pub proof fn lemma_nested_lists_of<T>(lists: Vec<Vec<T>>) -> (x: NestedLists<T>)
    ensures
        x@ == Seq::new(lists@.len(), |i: int| lists@[i]@),
{
    NestedLists { lists }
}

} // verus!
