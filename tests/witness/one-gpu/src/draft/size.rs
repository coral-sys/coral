//! **How big a record with a draft token is**: two steps, the last token's and the draft token's,
//! under the token rule with room for draft tokens.
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use vstd::prelude::*;

verus! {

/// The most steps that a record may run: the last token's, and one draft token's.
pub const ROWS: i64 = 2;

/// The tokens' first byte in a block of client values, after the two positions.
pub const TOKEN_AT: i64 = 16;

/// The settings' first byte, after the two tokens.
pub const SETTINGS_AT: i64 = 24;

/// The position's first byte in a block of client values.
pub const POSITION_AT: i64 = 0;

/// The entry facts of the token plan that say where a record's position, its token and its settings
/// are.
pub const LEAF_FACTS: (usize, usize, usize) = (1, 2, 3);

/// The formats of a position, a token and a setting.
pub const LEAF_FORMATS: (u64, u64, u64) = (1, 0, 0);

/// The words of 4 bytes of a block.
pub const BLOCK_WORDS: i64 = 20;

/// The step rule's name in the plan data.
pub open spec fn rule_name() -> Seq<char> {
    "coral/sample-one"@
}

/// The most steps that the rule may keep of one request in a record: a token and three draft
/// tokens. This deployment has room for one.
pub open spec fn rule_width() -> nat {
    4
}

/// What the rule's words have behind the vocabulary: the most steps of a record.
pub open spec fn more_words() -> Seq<nat> {
    seq![rule_width()]
}

/// `more_words` behind the words `w`.
pub fn with_more_words(w: Vec<u64>) -> (r: Vec<u64>)
    ensures
        attr_words(r@) == attr_words(w@) + more_words(),
{
    let mut r = w;
    r.push(4);
    assert(attr_words(r@) =~= attr_words(w@) + more_words());
    r
}

/// The step rule's name, as a string.
pub fn rule_id() -> (r: &'static str)
    ensures
        r@ == rule_name(),
{
    "coral/sample-one"
}

} // verus!
