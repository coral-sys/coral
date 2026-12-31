//! **How big a record of the token example is**, and its step rule's name. `data`, `deploy`,
//! `views`, `plan_parts` and `startup` read the sizes from here, so that they are one text for a
//! deployment with more steps a record too.
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use vstd::prelude::*;

verus! {

/// The most steps that a record may run.
pub const ROWS: i64 = 1;

/// The token's first byte in a block of client values, after the positions.
pub const TOKEN_AT: i64 = 8;

/// The settings' first byte, after the tokens.
pub const SETTINGS_AT: i64 = 12;

/// The position's first byte in a block of client values.
pub const POSITION_AT: i64 = 0;

/// The entry facts of the token plan that say where a record's position, its token and its settings
/// are.
pub const LEAF_FACTS: (usize, usize, usize) = (1, 2, 3);

/// The formats of a position, a token and a setting.
pub const LEAF_FORMATS: (u64, u64, u64) = (1, 0, 0);

/// The words of 4 bytes of a block.
pub const BLOCK_WORDS: i64 = 10;

/// The step rule's name in the plan data.
pub open spec fn rule_name() -> Seq<char> {
    "coral/sample-one"@
}

/// The most steps that the rule may keep of one request in a record.
pub open spec fn rule_width() -> nat {
    1
}

/// What the rule's words have behind the vocabulary: nothing, for one step a record.
pub open spec fn more_words() -> Seq<nat> {
    Seq::empty()
}

/// `more_words` behind the words `w`.
pub fn with_more_words(w: Vec<u64>) -> (r: Vec<u64>)
    ensures
        attr_words(r@) == attr_words(w@) + more_words(),
{
    assert(attr_words(w@) + more_words() =~= attr_words(w@));
    w
}

/// The step rule's name, as a string.
pub fn rule_id() -> (r: &'static str)
    ensures
        r@ == rule_name(),
{
    "coral/sample-one"
}

} // verus!
