//! **A digest names no one text** (`lemma_a_digest_names_no_one_text`): why each premise over the
//! texts of a session speaks of the strings that it was opened with, and never of "every text with
//! these digests". There are more texts than digests, so some two have one, also of those that
//! begin with the lines for one program's data. A premise about all of them asks what nobody can
//! have shown, and is almost surely false; a theorem under it says nothing.
//!
//! It is so of every function to 32 bytes, and no fault of SHA-256. That nobody finds two such
//! texts is what is believed of that one.
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::{head, lemma_head, said_by, text_says};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramWire;
use vstd::prelude::*;

verus! {

/// How many lists of `n` bytes there are.
spec fn lists_of(n: nat) -> nat
    decreases n,
{
    if n == 0 {
        1
    } else {
        256 * lists_of((n - 1) as nat)
    }
}

// verus-lint: allow(bytes): what is counted is the lists of 32 bytes that a digest can be
/// The number that the bytes are, the highest first.
spec fn number_of(d: Seq<u8>) -> nat
    decreases d.len(),
{
    if d.len() == 0 {
        0
    } else {
        256 * number_of(d.drop_last()) + d.last() as nat
    }
}

/// It is one of as many as there are lists of that length.
proof fn lemma_number_fits(d: Seq<u8>)
    ensures
        number_of(d) < lists_of(d.len()),
    decreases d.len(),
{
    if d.len() > 0 {
        lemma_number_fits(d.drop_last());
        assert(number_of(d.drop_last()) + 1 <= lists_of((d.len() - 1) as nat));
    }
}

/// Two lists of one length with one number are one.
proof fn lemma_one_number(a: Seq<u8>, b: Seq<u8>)
    requires
        a.len() == b.len(),
        number_of(a) == number_of(b),
    ensures
        a == b,
    decreases a.len(),
{
    if a.len() > 0 {
        let (x, y) = (number_of(a.drop_last()), number_of(b.drop_last()));
        assert(a.last() == b.last() && x == y) by {
            let (p, q) = (a.last() as nat, b.last() as nat);
            assert(256 * x + p == 256 * y + q && p < 256 && q < 256);
        }
        lemma_one_number(a.drop_last(), b.drop_last());
        assert(a =~= a.drop_last().push(a.last()));
        assert(b =~= b.drop_last().push(b.last()));
    } else {
        assert(a =~= b);
    }
}

/// Of one thing more than there are holes, some two are in one.
proof fn lemma_two_in_one_hole(hole: spec_fn(nat) -> nat, holes: nat) -> (r: (nat, nat))
    requires
        forall|i: nat| i <= holes ==> #[trigger] hole(i) < holes,
    ensures
        r.0 < r.1 <= holes,
        hole(r.0) == hole(r.1),
    decreases holes,
{
    if holes == 0 {
        assert(hole(0) < 0);
        (0, 0)
    } else {
        let last = (holes - 1) as nat;
        if exists|i: nat| i <= last && #[trigger] hole(i) == last {
            let at = choose|i: nat| i <= last && #[trigger] hole(i) == last;
            if exists|j: nat| j <= holes && j != at && #[trigger] hole(j) == last {
                let j = choose|j: nat| j <= holes && j != at && #[trigger] hole(j) == last;
                if at < j {
                    (at, j)
                } else {
                    (j, at)
                }
            } else {
                // The last thing takes the place of the one that is in the last hole.
                let other = |i: nat|
                    if i == at {
                        hole(holes)
                    } else {
                        hole(i)
                    };
                assert forall|i: nat| i <= last implies #[trigger] other(i) < last by {
                    let k = if i == at {
                        holes
                    } else {
                        i
                    };
                    assert(hole(k) < holes && hole(k) != last);
                }
                let (a, b) = lemma_two_in_one_hole(other, last);
                assert(other(a) == other(b));
                if a == at {
                    (b, holes)
                } else if b == at {
                    (a, holes)
                } else {
                    (a, b)
                }
            }
        } else {
            assert forall|i: nat| i <= last implies #[trigger] hole(i) < last by {
                assert(hole(i) < holes && hole(i) != last);
            }
            lemma_two_in_one_hole(hole, last)
        }
    }
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **Two different texts begin with the lines for one program's data and have one digest**,
/// whatever function to 32 bytes `digest` is.
pub proof fn lemma_a_digest_names_no_one_text(
    digest: spec_fn(Seq<u8>) -> Seq<u8>,
    wire: ProgramWire,
) -> (r: (Seq<u8>, Seq<u8>))
    requires
        forall|text: Seq<u8>| #[trigger] digest(text).len() == 32,
    ensures
        r.0 != r.1,
        text_says(r.0, wire) && text_says(r.1, wire),
        digest(r.0) == digest(r.1),
{
    let rest = |i: nat| Seq::new(i, |k: int| 0u8);
    let text = |i: nat| head(said_by(wire), rest(i));
    let hole = |i: nat| number_of(digest(text(i)));
    assert forall|i: nat| i <= lists_of(32) implies #[trigger] hole(i) < lists_of(32) by {
        assert(digest(text(i)).len() == 32);
        lemma_number_fits(digest(text(i)));
    }
    let (i, j) = lemma_two_in_one_hole(hole, lists_of(32));
    let (a, b) = (text(i), text(j));
    assert(digest(a).len() == 32 && digest(b).len() == 32 && hole(i) == hole(j));
    lemma_one_number(digest(a), digest(b));
    assert(a != b) by {
        if a == b {
            lemma_head(said_by(wire), rest(i), said_by(wire), rest(j));
            assert(rest(i).len() == i && rest(j).len() == j);
        }
    }
    assert(text_says(a, wire) && text_says(b, wire)) by {
        reveal(text_says);
    }
    (a, b)
}

} // verus!
