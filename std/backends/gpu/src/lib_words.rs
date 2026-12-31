//! **The argument words of a library launch.** A launch of a matrix product or of a collective is a
//! list of words, as a kernel's is, and the library's call is made from them. This module says
//! which word is which, reads each at its width, and says which words must be multiples of the
//! numbers that a target gives for its matrix library ([`product_multiples`]). The server's raw
//! calls (`crate::backend::vendor`) use it. `qualify` runs the server's own session, so a run on a
//! GPU tests the map that the server uses.
use crate::backend::{REFUSED_EMPTY_COLL, REFUSED_PTR_DEVICE, REFUSED_SCALAR, REFUSED_WORDS};
use coral_runtime_plugin::plugin::resolve::ResolvedWord;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{slot_word_valid, SlotWord};
use vstd::prelude::*;

verus! {

/// A product's first word: the weight, the library's operand A.
pub const WEIGHT: usize = 0;

/// The input, operand B.
pub const X: usize = 1;

/// The output, operands C and D: no product that is served adds to its output.
pub const D: usize = 2;

/// The number of rows.
pub const ROWS: usize = 3;

/// The workspace, a null word when there is none.
pub const WORKSPACE: usize = 4;

/// The workspace's size in bytes.
pub const WORKSPACE_LEN: usize = 5;

/// How many words a product has.
pub const PRODUCT_WORDS: usize = 6;

/// The collective that sums over the ranks in place. Its words are the buffer and the number of
/// elements.
pub const ALL_REDUCE: u8 = 0;

/// The collective that concatenates the parts of all ranks. Its words are the send buffer, the
/// receive buffer and the number of elements in one part.
pub const ALL_GATHER: u8 = 1;

/// The op code of a sum of which each rank keeps its own block.
pub const REDUCE_SCATTER: u8 = 3;

/// Whether word `w` is the number `n`, passed at a width that holds it.
pub closed spec fn is_number(w: ResolvedWord, n: u64) -> bool {
    w is Scalar && w->value == n && slot_word_valid(w.den())
}

/// Whether word `w` is the address `a` of device `dev`.
pub closed spec fn is_address(w: ResolvedWord, dev: u64, a: u64) -> bool {
    w == ResolvedWord::Ptr { device: dev, offset: a }
}

/// Whether a launch may pass the scalar `value` in `width` bytes.
#[allow(clippy::manual_range_contains, reason = "Verus has no specification for `contains` of a range")]
pub fn fits(value: i128, width: u64) -> (r: bool)
    ensures
        r == slot_word_valid(SlotWord::Scalar(Some(value as int), width as nat)),
{
    reveal(slot_word_valid);
    match width {
        4 => -0x8000_0000 <= value && value < 0x1_0000_0000,
        8 => -0x8000_0000_0000_0000 <= value && value < 0x1_0000_0000_0000_0000,
        _ => false,
    }
}

/// The number that `w` passes. A negative number, or one that does not fit its width, is refused.
fn number(w: &ResolvedWord) -> (r: Result<u64, i32>)
    ensures
        r matches Ok(n) ==> is_number(*w, n),
{
    match *w {
        ResolvedWord::Scalar { value, width } => {
            if value < 0 || !fits(value, width) {
                return Err(REFUSED_SCALAR);
            }
            reveal(slot_word_valid);
            Ok(value as u64)
        },
        _ => Err(REFUSED_WORDS),
    }
}

/// The address on `dev` that `w` names, or 0 for a null word. An address on another device is
/// refused.
fn address_or_null(w: &ResolvedWord, dev: u64) -> (r: Result<u64, i32>)
    ensures
        r matches Ok(a) ==> is_address(*w, dev, a) || (*w is Null && a == 0),
{
    match *w {
        ResolvedWord::Ptr { device, offset } => if device == dev {
            Ok(offset)
        } else {
            Err(REFUSED_PTR_DEVICE)
        },
        ResolvedWord::Null => Ok(0),
        ResolvedWord::Scalar { value, width } => if fits(value, width) {
            Err(REFUSED_WORDS)
        } else {
            Err(REFUSED_SCALAR)
        },
    }
}

/// The address on `dev` that `w` names.
fn address(w: &ResolvedWord, dev: u64) -> (r: Result<u64, i32>)
    ensures
        r matches Ok(a) ==> is_address(*w, dev, a),
{
    match *w {
        ResolvedWord::Null => Err(REFUSED_WORDS),
        _ => address_or_null(w, dev),
    }
}

/// The operands and sizes that a product's words give.
pub struct Product {
    /// The library's operands A, B, C and D.
    pub operands: [u64; 4],
    /// The number of rows.
    pub rows: u64,
    /// The workspace, 0 for none.
    pub workspace: u64,
    /// Its size in bytes.
    pub workspace_len: u64,
}

/// **A product's call from its words**, on device `dev`. Refused: a wrong number of words, a word
/// of another kind or device, a number that does not fit its width, and a null operand.
pub fn product(w: &[ResolvedWord], dev: u64) -> (r: Result<Product, i32>)
    ensures
        r matches Ok(p) ==> {
            &&& w@.len() == PRODUCT_WORDS
            &&& is_address(w@[WEIGHT as int], dev, p.operands@[0]) && p.operands@[0] != 0
            &&& is_address(w@[X as int], dev, p.operands@[1]) && p.operands@[1] != 0
            &&& is_address(w@[D as int], dev, p.operands@[2]) && p.operands@[2] != 0
                && p.operands@[3] == p.operands@[2]
            &&& is_number(w@[ROWS as int], p.rows)
            &&& is_address(w@[WORKSPACE as int], dev, p.workspace) || (w@[WORKSPACE as int] is Null
                && p.workspace == 0)
            &&& is_number(w@[WORKSPACE_LEN as int], p.workspace_len)
        },
{
    if w.len() != PRODUCT_WORDS {
        return Err(REFUSED_WORDS);
    }
    let weight = address_or_null(&w[WEIGHT], dev)?;
    let x = address_or_null(&w[X], dev)?;
    let d = address_or_null(&w[D], dev)?;
    let workspace = address_or_null(&w[WORKSPACE], dev)?;
    if weight == 0 || x == 0 || d == 0 {
        return Err(REFUSED_WORDS);
    }
    let rows = number(&w[ROWS])?;
    let workspace_len = number(&w[WORKSPACE_LEN])?;
    Ok(Product { operands: [weight, x, d, d], rows, workspace, workspace_len })
}

/// The number of rows in the words of a product, as they pass it, or `None` when they are not a
/// product's words.
pub fn rows_of(w: &[ResolvedWord]) -> (r: Option<i128>)
    ensures
        r == if w@.len() == PRODUCT_WORDS && w@[ROWS as int] is Scalar {
            Some(w@[ROWS as int]->value)
        } else {
            None
        },
{
    if w.len() != PRODUCT_WORDS {
        return None;
    }
    match &w[ROWS] {
        ResolvedWord::Scalar { value, .. } => Some(*value),
        _ => None,
    }
}

/// **What each word of a product must be a multiple of**, for a library that requires `operand` of
/// its operands and `workspace` of its workspace.
pub closed spec fn multiples(operand: u64, workspace: u64) -> Seq<u64> {
    Seq::new(
        PRODUCT_WORDS as nat,
        |i: int|
            if i == ROWS || i == WORKSPACE_LEN {
                1
            } else if i == WORKSPACE {
                workspace
            } else {
                operand
            },
    )
}

/// The executable form of `multiples`, which a specification may call too.
#[verifier::allow_in_spec]
pub fn product_multiples(operand: u64, workspace: u64) -> (r: [u64; 6])
    ensures
        r@ == multiples(operand, workspace),
    returns
        [operand, operand, operand, 1u64, workspace, 1u64],
{
    let r = [operand, operand, operand, 1, workspace, 1];
    assert(r@ =~= multiples(operand, workspace));
    r
}

/// The buffers and the element count that a collective's words give.
pub struct Coll {
    /// What is sent.
    pub send: u64,
    /// Where the result goes.
    pub recv: u64,
    /// The number of elements.
    pub count: u64,
}

/// **One rank's collective from its words**, on device `dev`. Refused: a collective that is not
/// served, a wrong number of words, a word of another kind or device, a number that does not fit
/// its width, and a count of zero, because a rank may then return without waiting for the others.
pub fn coll(op: u8, w: &[ResolvedWord], dev: u64) -> (r: Result<Coll, i32>)
    ensures
        r matches Ok(c) ==> {
            &&& c.count != 0
            &&& op == ALL_REDUCE && w@.len() == 2 && c.recv == c.send && is_address(
                w@[0],
                dev,
                c.send,
            ) && is_number(w@[1], c.count) || (op == ALL_GATHER || op == REDUCE_SCATTER) && w@.len()
                == 3 && is_address(w@[0], dev, c.send) && is_address(w@[1], dev, c.recv)
                && is_number(w@[2], c.count)
        },
{
    let c = if op == ALL_REDUCE && w.len() == 2 {
        let at = address(&w[0], dev)?;
        Coll { send: at, recv: at, count: number(&w[1])? }
    } else if (op == ALL_GATHER || op == REDUCE_SCATTER) && w.len() == 3 {
        let (send, recv) = (address(&w[0], dev)?, address(&w[1], dev)?);
        Coll { send, recv, count: number(&w[2])? }
    } else {
        return Err(REFUSED_WORDS);
    };
    if c.count == 0 {
        return Err(REFUSED_EMPTY_COLL);
    }
    Ok(c)
}

} // verus!
