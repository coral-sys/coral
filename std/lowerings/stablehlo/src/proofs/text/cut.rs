//! **Equal texts are cut at equal places**: what every other piece of the reading rests on.
use vstd::prelude::*;

verus! {

/// Each character of `s` is one of `p`.
#[verifier::opaque]
pub open spec fn made_of(s: Seq<char>, p: spec_fn(char) -> bool) -> bool {
    forall|i: int| 0 <= i < s.len() ==> p(#[trigger] s[i])
}

/// `s` ends, or goes on with a character that is none of `p`.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn stops(s: Seq<char>, p: spec_fn(char) -> bool) -> bool {
    s.len() == 0 || !p(s[0])
}

/// What stands behind the same beginning is the same.
pub proof fn lemma_behind(l: Seq<char>, x: Seq<char>, y: Seq<char>)
    requires
        l + x == l + y,
    ensures
        x == y,
{
    let (a, b) = (l + x, l + y);
    assert(a.len() == l.len() + x.len() && b.len() == l.len() + y.len());
    assert(x.len() == y.len());
    assert forall|i: int| 0 <= i < x.len() implies x[i] == y[i] by {
        assert(a[l.len() + i] == x[i]);
        assert(b[l.len() + i] == y[i]);
    }
    assert(x =~= y);
}

/// **Two texts that begin with characters of `p` and go on with another one** have the same
/// beginning and the same rest.
pub proof fn lemma_until(
    a: Seq<char>,
    x: Seq<char>,
    b: Seq<char>,
    y: Seq<char>,
    p: spec_fn(char) -> bool,
)
    requires
        a + x == b + y,
        made_of(a, p) && made_of(b, p),
        stops(x, p) && stops(y, p),
    ensures
        a == b,
        x == y,
{
    reveal(made_of);
    let all = a + x;
    if a.len() < b.len() {
        assert(all[a.len() as int] == b[a.len() as int]);
        assert(all[a.len() as int] == x[0]);
    } else if b.len() < a.len() {
        assert(all[b.len() as int] == a[b.len() as int]);
        assert((b + y)[b.len() as int] == y[0]);
    }
    assert(a =~= all.take(a.len() as int));
    assert(b =~= (b + y).take(b.len() as int));
    lemma_behind(a, x, y);
}

/// The same from the end: `x` and `y` are empty or end with a character that is none of `p`.
pub proof fn lemma_from(
    x: Seq<char>,
    a: Seq<char>,
    y: Seq<char>,
    b: Seq<char>,
    p: spec_fn(char) -> bool,
)
    requires
        x + a == y + b,
        made_of(a, p) && made_of(b, p),
        x.len() == 0 || !p(x.last()),
        y.len() == 0 || !p(y.last()),
    ensures
        a == b,
        x == y,
{
    reveal(made_of);
    let all = x + a;
    assert(all.len() == y.len() + b.len());
    if a.len() < b.len() {
        let at = x.len() - 1;
        assert(all[at] == x.last());
        assert((y + b)[at] == b[at - y.len()]);
    } else if b.len() < a.len() {
        let at = y.len() - 1;
        assert((y + b)[at] == y.last());
        assert(all[at] == a[at - x.len()]);
    }
    assert(x =~= all.take(x.len() as int));
    assert(y =~= (y + b).take(y.len() as int));
    lemma_behind(x, a, b);
}

/// A sum of three may be cut behind the first.
pub proof fn lemma_joined(a: Seq<char>, b: Seq<char>, c: Seq<char>)
    ensures
        (a + b) + c == a + (b + c),
{
    assert((a + b) + c =~= a + (b + c));
}

/// The empty text in front changes nothing.
pub proof fn lemma_nothing_first(a: Seq<char>)
    ensures
        ""@ + a == a,
        Seq::<char>::empty() + a == a,
{
    reveal_strlit("");
    assert(""@ + a =~= a);
    assert(Seq::<char>::empty() + a =~= a);
}

/// The empty text behind changes nothing.
pub proof fn lemma_nothing_behind(a: Seq<char>)
    ensures
        a + Seq::<char>::empty() == a,
        a + ""@ == a,
{
    reveal_strlit("");
    assert(a + ""@ =~= a);
    assert(a + Seq::<char>::empty() =~= a);
}

/// What a text begins with, if something stands first.
pub proof fn lemma_first(l: Seq<char>, x: Seq<char>)
    requires
        l.len() > 0,
    ensures
        (l + x).len() > 0,
        (l + x)[0] == l[0],
{
}

/// Two parts of such characters are one.
pub proof fn lemma_made_of_both(a: Seq<char>, b: Seq<char>, p: spec_fn(char) -> bool)
    requires
        made_of(a, p) && made_of(b, p),
    ensures
        made_of(a + b, p),
{
    reveal(made_of);
    assert forall|i: int| 0 <= i < (a + b).len() implies p(#[trigger] (a + b)[i]) by {
        if i < a.len() {
            assert((a + b)[i] == a[i]);
        } else {
            assert((a + b)[i] == b[i - a.len()]);
        }
    }
}

/// Characters of `p` are characters of `q`, if each one of `p` is one of `q`.
pub proof fn lemma_made_of_more(s: Seq<char>, p: spec_fn(char) -> bool, q: spec_fn(char) -> bool)
    requires
        made_of(s, p),
        forall|c: char| #[trigger] p(c) ==> q(c),
    ensures
        made_of(s, q),
{
    reveal(made_of);
}

// ---------------------------------------------------------------- A sum from the left is one from
// the right
/// Of 4 parts.
pub proof fn lemma_right_4(a: Seq<char>, b: Seq<char>, c: Seq<char>, d: Seq<char>)
    ensures
        a + b + c + d == a + (b + (c + d)),
{
    lemma_joined(a + b, c, d);
    lemma_joined(a, b, c + d);
}

/// Of 5 parts.
pub proof fn lemma_right_5(a: Seq<char>, b: Seq<char>, c: Seq<char>, d: Seq<char>, e: Seq<char>)
    ensures
        a + b + c + d + e == a + (b + (c + (d + e))),
{
    lemma_right_4(a + b, c, d, e);
    lemma_joined(a, b, c + (d + e));
}

/// Of 6 parts.
pub proof fn lemma_right_6(
    a: Seq<char>,
    b: Seq<char>,
    c: Seq<char>,
    d: Seq<char>,
    e: Seq<char>,
    f: Seq<char>,
)
    ensures
        a + b + c + d + e + f == a + (b + (c + (d + (e + f)))),
{
    lemma_right_5(a + b, c, d, e, f);
    lemma_joined(a, b, c + (d + (e + f)));
}

/// Of 7 parts.
pub proof fn lemma_right_7(
    a: Seq<char>,
    b: Seq<char>,
    c: Seq<char>,
    d: Seq<char>,
    e: Seq<char>,
    f: Seq<char>,
    g: Seq<char>,
)
    ensures
        a + b + c + d + e + f + g == a + (b + (c + (d + (e + (f + g))))),
{
    lemma_right_6(a + b, c, d, e, f, g);
    lemma_joined(a, b, c + (d + (e + (f + g))));
}

// ---------------------------------------------------------------- Parts added one by one are added
// as one
/// Of 3 parts.
pub proof fn lemma_added_3(z: Seq<char>, a: Seq<char>, b: Seq<char>, c: Seq<char>)
    ensures
        z + a + b + c == z + (a + b + c),
{
    lemma_right_4(z, a, b, c);
    lemma_joined(a, b, c);
}

/// Of 4 parts.
pub proof fn lemma_added_4(z: Seq<char>, a: Seq<char>, b: Seq<char>, c: Seq<char>, d: Seq<char>)
    ensures
        z + a + b + c + d == z + (a + b + c + d),
{
    lemma_right_5(z, a, b, c, d);
    lemma_right_4(a, b, c, d);
}

/// Of 6 parts.
pub proof fn lemma_added_6(
    z: Seq<char>,
    a: Seq<char>,
    b: Seq<char>,
    c: Seq<char>,
    d: Seq<char>,
    e: Seq<char>,
    f: Seq<char>,
)
    ensures
        z + a + b + c + d + e + f == z + (a + b + c + d + e + f),
{
    lemma_right_7(z, a, b, c, d, e, f);
    lemma_right_6(a, b, c, d, e, f);
}

} // verus!
