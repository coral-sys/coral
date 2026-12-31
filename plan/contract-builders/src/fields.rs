//! **The arguments of a launch are one flat list**, an entry of the build's table for each: a
//! struct passed by value is its fields, in the order of their bytes, at the struct's own place
//! among the parameters of the binary. The backend packs the list by a layout of its own, made from
//! the same files as the table; this holds the table to the order that a contract counts by
//! (`fields_in_order`).
use crate::contract::BuildParam;
use crate::num::WhyNot;
use vstd::prelude::*;

verus! {

/// Where a field of a struct passed by value lies.
#[derive(Clone, Copy)]
pub struct FieldAt {
    /// The number of the struct among the binary's own parameters.
    pub param: u32,
    /// The field's first byte in the struct.
    pub at: u32,
}

/// The number of the first parameter of the binary from `n` on that has an entry. A struct of which
/// the kernel reads no byte has none, and `unread` are the numbers of those.
pub closed spec fn next_read(unread: Seq<u32>, n: int, most: nat) -> int
    decreases most,
{
    if most > 0 && exists|i: int| 0 <= i < unread.len() && #[trigger] unread[i] == n {
        next_read(unread, n + 1, (most - 1) as nat)
    } else {
        n
    }
}

/// The number, among the binary's own parameters, of what the first `n` entries end with, -1 where
/// there is none; nothing if they are not in the binary's order: an entry goes on in the struct of
/// the one before it, at a later byte, or is, or begins, the binary's next parameter that has an
/// entry.
pub closed spec fn read_up_to(all: Seq<BuildParam>, unread: Seq<u32>, n: int) -> Option<int>
    decreases n,
{
    if n <= 0 {
        Some(-1)
    } else {
        match read_up_to(all, unread, n - 1) {
            None => None,
            Some(before) => {
                let next = next_read(unread, before + 1, unread.len());
                match all[n - 1].field {
                    None => Some(next),
                    Some(f) => if n > 1 && (all[n - 2].field matches Some(g) && g.param
                        == f.param) {
                        if all[n - 2].field->Some_0.at < f.at {
                            Some(before)
                        } else {
                            None
                        }
                    } else if f.param == next {
                        Some(next)
                    } else {
                        None
                    },
                }
            },
        }
    }
}

/// The entries `all` of a build stand in the order of the binary's own parameters, those of a
/// struct together and in the order of their bytes.
pub closed spec fn fields_in_order(all: Seq<BuildParam>, unread: Seq<u32>) -> bool {
    read_up_to(all, unread, all.len() as int) is Some
}

/// Whether `n` is one of `unread`.
fn is_unread(unread: &Vec<u32>, n: u64) -> (r: bool)
    ensures
        r == exists|i: int| 0 <= i < unread@.len() && #[trigger] unread@[i] == n,
{
    let mut i = 0;
    while i < unread.len()
        invariant
            i <= unread@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] unread@[j] != n,
        decreases unread@.len() - i,
    {
        if unread[i] as u64 == n {
            return true;
        }
        i += 1;
    }
    false
}

/// [`next_read`], worked out.
fn next_of(unread: &Vec<u32>, from: u64) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == next_read(unread@, from as int, unread@.len()),
{
    let mut n = from;
    let mut left = unread.len();
    while left > 0
        invariant
            left <= unread@.len(),
            next_read(unread@, from as int, unread@.len()) == next_read(
                unread@,
                n as int,
                left as nat,
            ),
        decreases left,
    {
        if !is_unread(unread, n) {
            return Some(n);
        }
        if n == u64::MAX {
            return None;
        }
        n += 1;
        left -= 1;
    }
    Some(n)
}

const TURNED: WhyNot =
    "the table lists the fields of a struct in another order than the binary takes them";

/// Whether the entries `all` stand in the order of the binary's own parameters.
pub fn check_fields(all: &Vec<BuildParam>, unread: &Vec<u32>) -> (r: Result<(), WhyNot>)
    ensures
        r is Ok ==> fields_in_order(all@, unread@),
{
    // One more than the number that the entries before `i` end with.
    let mut next: u64 = 0;
    let mut i = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            read_up_to(all@, unread@, i as int) == Some(next - 1),
        decreases all@.len() - i,
    {
        let goes_on = match (
            all[i].field,
            if i > 0 {
                all[i - 1].field
            } else {
                None
            },
        ) {
            (Some(f), Some(g)) if f.param == g.param => {
                if g.at >= f.at {
                    return Err(TURNED);
                }
                true
            },
            _ => false,
        };
        if !goes_on {
            let Some(n) = next_of(unread, next) else {
                return Err(TURNED);
            };
            if let Some(f) = all[i].field {
                if f.param as u64 != n {
                    return Err(TURNED);
                }
            }
            if n == u64::MAX {
                return Err(TURNED);
            }
            next = n + 1;
        }
        i += 1;
    }
    Ok(())
}

} // verus!
