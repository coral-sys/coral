//! **The digest of a launch** ([`launch_digest`]), by which a plan names the kernel that it
//! launches: the SHA-256 of the bytes that encode the launch's code and how it is launched
//! ([`LaunchKey`]). This is verified code: the hashed bytes are exactly those of the specification
//! `launch_said`.
//!
//! Each part is preceded by its length and each word by a byte for its form, so no byte can be read
//! as belonging to a neighbouring part: equal bytes are of one code, one kind and the same words
//! (`lemma_launch_said_once`). That two launches have two digests is SHA-256's to give, and
//! trusted.
#![allow(
    clippy::redundant_as_str,
    reason = "Verus has a specification for the bytes of a str, not for those of a String"
)]
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use coral_tcb::digest::sha256;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::bytes::u64_to_le_bytes;
#[cfg(verus_keep_ghost)]
use vstd::bytes::{lemma_auto_spec_u64_to_from_le_bytes, spec_u64_from_le_bytes, spec_u64_to_le_bytes};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
#[cfg(verus_keep_ghost)]
use vstd::string::*;
#[cfg(verus_keep_ghost)]
use vstd::utf8::{encode_utf8, encode_utf8_decode_utf8};

verus! {

// ---------------------------------------------------------------- How a launch is made
/// **How a code object or library call is launched**: a kind, and the kind's words in the order
/// that `crate::key` defines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchKey {
    /// The kind, for example `coral.simt/kernel-code`.
    pub kind: String,
    /// The kind's words.
    pub words: Vec<KeyWord>,
}

/// **One word of a [`LaunchKey`]**. Its form is encoded with its value, so words of different forms
/// never have the same bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyWord {
    /// A non-negative integer.
    Nat(u64),
    /// A signed integer.
    Int(i64),
    /// The bytes of a text (a symbol, or an environment variable's name or value).
    Text(Vec<u8>),
    /// Raw bytes (a serialized algorithm).
    Bytes(Vec<u8>),
    /// A value that is not set (an unset environment variable).
    Absent,
}

/// What a [`KeyWord`] says, for specifications.
pub enum WordView {
    /// [`KeyWord::Nat`].
    Nat(u64),
    /// [`KeyWord::Int`].
    Int(i64),
    /// [`KeyWord::Text`].
    Text(Seq<u8>),
    /// [`KeyWord::Bytes`].
    Bytes(Seq<u8>),
    /// [`KeyWord::Absent`].
    Absent,
}

impl KeyWord {
    /// What the word says.
    spec fn said(self) -> WordView {
        match self {
            KeyWord::Nat(n) => WordView::Nat(n),
            KeyWord::Int(i) => WordView::Int(i),
            KeyWord::Text(t) => WordView::Text(t@),
            KeyWord::Bytes(b) => WordView::Bytes(b@),
            KeyWord::Absent => WordView::Absent,
        }
    }
}

impl LaunchKey {
    /// What its words say, in order.
    pub closed spec fn said(self) -> Seq<WordView> {
        self.words@.map_values(|w: KeyWord| w.said())
    }

    /// The key of kind `kind` without a word yet.
    pub(crate) fn of_kind(kind: &str) -> (r: LaunchKey)
        ensures
            r.kind@ == kind@ && r.said() == Seq::<WordView>::empty(),
    {
        let r = LaunchKey { kind: kind.to_owned(), words: Vec::new() };
        assert(r.said() =~= Seq::<WordView>::empty());
        r
    }

    /// Adds word `w` at the end.
    fn put(&mut self, w: KeyWord)
        ensures
            final(self).kind == old(self).kind,
            final(self).said() == old(self).said().push(w.said()),
    {
        self.words.push(w);
        assert(self.said() =~= old(self).said().push(w.said()));
    }

    /// Adds the number `n`.
    pub(crate) fn put_nat(&mut self, n: u64)
        ensures
            final(self).kind == old(self).kind,
            final(self).said() == old(self).said().push(WordView::Nat(n)),
    {
        self.put(KeyWord::Nat(n));
    }

    /// Adds the signed number `i`.
    pub(crate) fn put_int(&mut self, i: i64)
        ensures
            final(self).kind == old(self).kind,
            final(self).said() == old(self).said().push(WordView::Int(i)),
    {
        self.put(KeyWord::Int(i));
    }

    /// Adds the text whose bytes are `t`.
    pub(crate) fn put_text(&mut self, t: &[u8])
        ensures
            final(self).kind == old(self).kind,
            final(self).said() == old(self).said().push(WordView::Text(t@)),
    {
        self.put(KeyWord::Text(slice_to_vec(t)));
    }

    /// Adds the bytes `b`.
    pub(crate) fn put_bytes(&mut self, b: Vec<u8>)
        ensures
            final(self).kind == old(self).kind,
            final(self).said() == old(self).said().push(WordView::Bytes(b@)),
    {
        self.put(KeyWord::Bytes(b));
    }

    /// Adds the word for a value that is not set.
    pub(crate) fn put_absent(&mut self)
        ensures
            final(self).kind == old(self).kind,
            final(self).said() == old(self).said().push(WordView::Absent),
    {
        self.put(KeyWord::Absent);
    }
}

// ---------------------------------------------------------------- Lists, one element after another
/// What `f` gives for each of `xs`, one after another.
pub(crate) closed spec fn joined<A, T>(xs: Seq<A>, f: spec_fn(A) -> Seq<T>) -> Seq<T>
    decreases xs.len(),
{
    if xs.len() == 0 {
        Seq::empty()
    } else {
        joined(xs.drop_last(), f) + f(xs.last())
    }
}

/// **Where what `f` gives for one element ends can be told from the front**: of two sequences that
/// begin with what `f` gives for an element with `ok`, equal ones begin with the same element and
/// go on alike.
#[verifier::opaque]
pub(crate) open spec fn delimits<A, T>(f: spec_fn(A) -> Seq<T>, ok: spec_fn(A) -> bool) -> bool {
    forall|a: A, b: A, x: Seq<T>, y: Seq<T>|
        #![trigger f(a) + x, f(b) + y]
        ok(a) && ok(b) && f(a) + x == f(b) + y ==> a == b && x == y
}

/// None of `xs` gives nothing: where a loop over `xs` begins.
pub(crate) proof fn lemma_joined_from<A, T>(xs: Seq<A>, f: spec_fn(A) -> Seq<T>)
    ensures
        joined(xs.take(0), f) == Seq::<T>::empty(),
{
    assert(xs.take(0) =~= Seq::<A>::empty());
}

/// One more element adds what `f` gives for it.
pub(crate) proof fn lemma_joined_more<A, T>(xs: Seq<A>, i: int, f: spec_fn(A) -> Seq<T>)
    requires
        0 <= i < xs.len(),
    ensures
        joined(xs.take(i + 1), f) == joined(xs.take(i), f) + f(xs[i]),
{
    let t = xs.take(i + 1);
    assert(t.drop_last() =~= xs.take(i) && t.last() == xs[i]);
}

/// Two lists whose elements give the same give the same.
pub(crate) proof fn lemma_joined_alike<A, B, T>(
    xs: Seq<A>,
    ys: Seq<B>,
    f: spec_fn(A) -> Seq<T>,
    g: spec_fn(B) -> Seq<T>,
)
    requires
        xs.len() == ys.len(),
        forall|i: int| 0 <= i < xs.len() ==> f(#[trigger] xs[i]) == g(ys[i]),
    ensures
        joined(xs, f) == joined(ys, g),
    decreases xs.len(),
{
    if xs.len() > 0 {
        let (p, q) = (xs.drop_last(), ys.drop_last());
        assert forall|i: int| 0 <= i < p.len() implies f(#[trigger] p[i]) == g(q[i]) by {
            assert(p[i] == xs[i] && q[i] == ys[i]);
        }
        lemma_joined_alike(p, q, f, g);
        assert(f(xs[xs.len() - 1]) == g(ys[xs.len() - 1]));
    }
}

/// Three parts one after another, however they are grouped.
pub(crate) proof fn lemma_regroup<T>(a: Seq<T>, b: Seq<T>, c: Seq<T>)
    ensures
        a + b + c == a + (b + c),
{
    assert(a + b + c =~= a + (b + c));
}

/// Two sequences whose first parts are equally long are equal part by part.
pub(crate) proof fn lemma_split<T>(a: Seq<T>, b: Seq<T>, x: Seq<T>, y: Seq<T>)
    requires
        a.len() == b.len(),
        a + x == b + y,
    ensures
        a == b && x == y,
{
    let (s, n) = (a + x, a.len() as int);
    assert(a =~= s.subrange(0, n) && b =~= s.subrange(0, n));
    assert(x =~= s.subrange(n, s.len() as int) && y =~= s.subrange(n, s.len() as int));
}

/// **Equal lists**: two lists of one length whose elements can be told apart, each followed by
/// something.
pub(crate) proof fn lemma_joined_once<A, T>(
    xs: Seq<A>,
    ys: Seq<A>,
    f: spec_fn(A) -> Seq<T>,
    ok: spec_fn(A) -> bool,
    x: Seq<T>,
    y: Seq<T>,
)
    requires
        delimits(f, ok),
        xs.len() == ys.len(),
        forall|i: int| 0 <= i < xs.len() ==> ok(#[trigger] xs[i]),
        forall|i: int| 0 <= i < ys.len() ==> ok(#[trigger] ys[i]),
        joined(xs, f) + x == joined(ys, f) + y,
    ensures
        xs == ys && x == y,
    decreases xs.len(),
{
    if xs.len() == 0 {
        assert(joined(xs, f) + x =~= x && joined(ys, f) + y =~= y);
        assert(xs =~= ys);
    } else {
        let (p, q, l, m) = (xs.drop_last(), ys.drop_last(), xs.last(), ys.last());
        assert(joined(xs, f) + x =~= joined(p, f) + (f(l) + x));
        assert(joined(ys, f) + y =~= joined(q, f) + (f(m) + y));
        assert forall|i: int| 0 <= i < p.len() implies ok(#[trigger] p[i]) by {
            assert(p[i] == xs[i]);
        }
        assert forall|i: int| 0 <= i < q.len() implies ok(#[trigger] q[i]) by {
            assert(q[i] == ys[i]);
        }
        lemma_joined_once(p, q, f, ok, f(l) + x, f(m) + y);
        assert(ok(xs[xs.len() - 1]) && ok(ys[ys.len() - 1]));
        assert(l == m && x == y) by {
            reveal(delimits);
        }
        assert(xs =~= p.push(l) && ys =~= q.push(m));
    }
}

// ---------------------------------------------------------------- Parts with their length
/// The length of `b` in eight bytes, least significant first, then `b`.
spec fn part(b: Seq<u8>) -> Seq<u8> {
    spec_u64_to_le_bytes(b.len() as u64) + b
}

fn put(b: &[u8], out: &mut Vec<u8>)
    ensures
        final(out)@ == old(out)@ + b@,
{
    let ghost was = out@;
    out.extend_from_slice(b);
    assert(out@ =~= was + b@);
}

fn put_number(n: u64, out: &mut Vec<u8>)
    ensures
        final(out)@ == old(out)@ + spec_u64_to_le_bytes(n),
{
    let b = u64_to_le_bytes(n);
    put(b.as_slice(), out);
}

fn put_part(b: &[u8], out: &mut Vec<u8>)
    ensures
        final(out)@ == old(out)@ + part(b@) && length_fits(b@),
{
    let ghost was = out@;
    put_number(b.len() as u64, out);
    put(b, out);
    assert(out@ =~= was + part(b@));
}

// ---------------------------------------------------------------- A launch
/// The bits of `i` in two's complement, as an unsigned number.
spec fn unsigned(i: i64) -> u64 {
    if i >= 0 {
        i as u64
    } else {
        (0x1_0000_0000_0000_0000 + i) as u64
    }
}

/// The bytes of one word: a byte for its form, then its value.
spec fn word_bytes(w: WordView) -> Seq<u8> {
    match w {
        WordView::Nat(n) => seq![0u8] + spec_u64_to_le_bytes(n),
        WordView::Int(i) => seq![1u8] + spec_u64_to_le_bytes(unsigned(i)),
        WordView::Text(t) => seq![2u8] + part(t),
        WordView::Bytes(b) => seq![3u8] + part(b),
        WordView::Absent => seq![4u8],
    }
}

/// `word_bytes`, as what each word of a list gives.
spec fn each_word() -> spec_fn(WordView) -> Seq<u8> {
    |w: WordView| word_bytes(w)
}

/// **The bytes of a launch**: the tag `coral/launch/1`, the code, the kind, the number of words,
/// then the words. `code` is the SHA-256 of its code object or of its library, `kind` and `words`
/// say how it is launched.
pub closed spec fn launch_said(code: Seq<u8>, kind: Seq<char>, words: Seq<WordView>) -> Seq<u8> {
    part(encode_utf8("coral/launch/1"@)) + (part(code) + (part(encode_utf8(kind)) + (
    spec_u64_to_le_bytes(words.len() as u64) + joined(words, each_word()))))
}

// ---------------------------------------------------------------- Equal bytes, equal launches
/// The length of `b` can be written in eight bytes.
spec fn length_fits(b: Seq<u8>) -> bool {
    b.len() <= u64::MAX
}

/// The length of the word's text or bytes, if it has some, can be.
spec fn word_fits(w: WordView) -> bool {
    match w {
        WordView::Text(b) | WordView::Bytes(b) => length_fits(b),
        _ => true,
    }
}

/// `word_fits`, as what is asked of each word of a list.
spec fn each_fits() -> spec_fn(WordView) -> bool {
    |w: WordView| word_fits(w)
}

/// **Every length in the launch can be written in eight bytes**, as it can of every launch that a
/// program holds ([`launch_digest`] says so).
pub closed spec fn launch_fits(code: Seq<u8>, kind: Seq<char>, words: Seq<WordView>) -> bool {
    &&& length_fits(code) && length_fits(encode_utf8(kind)) && words.len() <= u64::MAX
    &&& forall|i: int| 0 <= i < words.len() ==> word_fits(#[trigger] words[i])
}

/// Eight bytes give one number.
proof fn lemma_number_once(n: u64, m: u64, x: Seq<u8>, y: Seq<u8>)
    requires
        spec_u64_to_le_bytes(n) + x == spec_u64_to_le_bytes(m) + y,
    ensures
        n == m && x == y,
{
    lemma_auto_spec_u64_to_from_le_bytes();
    lemma_split(spec_u64_to_le_bytes(n), spec_u64_to_le_bytes(m), x, y);
    assert(spec_u64_from_le_bytes(spec_u64_to_le_bytes(n)) == n);
    assert(spec_u64_from_le_bytes(spec_u64_to_le_bytes(m)) == m);
}

/// A part ends where its length says.
proof fn lemma_part_once(a: Seq<u8>, b: Seq<u8>, x: Seq<u8>, y: Seq<u8>)
    requires
        length_fits(a) && length_fits(b),
        part(a) + x == part(b) + y,
    ensures
        a == b && x == y,
{
    assert(part(a) + x =~= spec_u64_to_le_bytes(a.len() as u64) + (a + x));
    assert(part(b) + y =~= spec_u64_to_le_bytes(b.len() as u64) + (b + y));
    lemma_number_once(a.len() as u64, b.len() as u64, a + x, b + y);
    lemma_split(a, b, x, y);
}

/// The bytes of a word after the one for its form.
spec fn word_rest(w: WordView) -> Seq<u8> {
    match w {
        WordView::Nat(n) => spec_u64_to_le_bytes(n),
        WordView::Int(i) => spec_u64_to_le_bytes(unsigned(i)),
        WordView::Text(b) | WordView::Bytes(b) => part(b),
        WordView::Absent => Seq::empty(),
    }
}

/// The byte for the form of a word.
spec fn word_form(w: WordView) -> u8 {
    match w {
        WordView::Nat(_) => 0,
        WordView::Int(_) => 1,
        WordView::Text(_) => 2,
        WordView::Bytes(_) => 3,
        WordView::Absent => 4,
    }
}

/// The bytes of a word and what follows them: its form, then the rest.
proof fn lemma_word_parts(w: WordView, x: Seq<u8>)
    ensures
        word_bytes(w) + x == seq![word_form(w)] + (word_rest(w) + x),
{
    let f = seq![word_form(w)];
    if w is Absent {
        assert(f + word_rest(w) =~= f);
    }
    lemma_regroup(f, word_rest(w), x);
}

/// A word ends where its form and its length say.
proof fn lemma_word_once(a: WordView, b: WordView, x: Seq<u8>, y: Seq<u8>)
    requires
        word_fits(a) && word_fits(b),
        word_bytes(a) + x == word_bytes(b) + y,
    ensures
        a == b && x == y,
{
    lemma_word_parts(a, x);
    lemma_word_parts(b, y);
    let (f, g) = (seq![word_form(a)], seq![word_form(b)]);
    lemma_split(f, g, word_rest(a) + x, word_rest(b) + y);
    assert(f[0] == g[0]);
    match (a, b) {
        (WordView::Nat(n), WordView::Nat(m)) => lemma_number_once(n, m, x, y),
        (WordView::Int(i), WordView::Int(j)) => lemma_number_once(unsigned(i), unsigned(j), x, y),
        (WordView::Text(s), WordView::Text(t)) => lemma_part_once(s, t, x, y),
        (WordView::Bytes(s), WordView::Bytes(t)) => lemma_part_once(s, t, x, y),
        _ => lemma_split(word_rest(a), word_rest(b), x, y),
    }
}

/// Every word can be told from the front.
proof fn lemma_words_delimited()
    ensures
        delimits(each_word(), each_fits()),
{
    reveal(delimits);
    let (f, ok) = (each_word(), each_fits());
    assert forall|a: WordView, b: WordView, x: Seq<u8>, y: Seq<u8>|
        #![trigger f(a) + x, f(b) + y]
        ok(a) && ok(b) && f(a) + x == f(b) + y implies a == b && x == y by {
        lemma_word_once(a, b, x, y);
    }
}

/// **Equal bytes are of one launch**: the same code, the same kind, the same words in the same
/// order.
pub proof fn lemma_launch_said_once(
    c: Seq<u8>,
    k: Seq<char>,
    v: Seq<WordView>,
    d: Seq<u8>,
    l: Seq<char>,
    w: Seq<WordView>,
)
    requires
        launch_fits(c, k, v) && launch_fits(d, l, w),
        launch_said(c, k, v) == launch_said(d, l, w),
    ensures
        c == d && k == l && v == w,
{
    let tag = part(encode_utf8("coral/launch/1"@));
    let (p, q) = (encode_utf8(k), encode_utf8(l));
    let (x, y) = (joined(v, each_word()), joined(w, each_word()));
    let (n, m) = (v.len() as u64, w.len() as u64);
    let (x1, y1) = (spec_u64_to_le_bytes(n) + x, spec_u64_to_le_bytes(m) + y);
    let (x2, y2) = (part(p) + x1, part(q) + y1);
    lemma_split(tag, tag, part(c) + x2, part(d) + y2);
    lemma_part_once(c, d, x2, y2);
    lemma_part_once(p, q, x1, y1);
    encode_utf8_decode_utf8(k);
    encode_utf8_decode_utf8(l);
    lemma_number_once(n, m, x, y);
    lemma_words_delimited();
    let (none, ok) = (Seq::<u8>::empty(), each_fits());
    assert(x + none =~= x && y + none =~= y);
    assert forall|i: int| 0 <= i < v.len() implies ok(#[trigger] v[i]) by {}
    assert forall|i: int| 0 <= i < w.len() implies ok(#[trigger] w[i]) by {}
    lemma_joined_once(v, w, each_word(), ok, none, none);
}

// ---------------------------------------------------------------- The bytes of an algorithm
/// Eight bytes of a number, least significant first, as what each word of an algorithm gives.
pub(crate) closed spec fn each_le() -> spec_fn(u64) -> Seq<u8> {
    |x: u64| spec_u64_to_le_bytes(x)
}

/// The bytes of an algorithm's words, each least significant first.
pub(crate) fn algo_bytes(data: &[u64; 8]) -> (r: Vec<u8>)
    ensures
        r@ == joined(data@, each_le()),
{
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    proof {
        lemma_joined_from(data@, each_le());
        assert(out@ =~= joined(data@.take(0), each_le()));
    }
    while i < 8
        invariant
            i <= 8 && data@.len() == 8,
            out@ == joined(data@.take(i as int), each_le()),
        decreases 8 - i,
    {
        let b = u64_to_le_bytes(data[i]);
        let ghost was = out@;
        out.extend_from_slice(b.as_slice());
        proof {
            lemma_joined_more(data@, i as int, each_le());
            assert(out@ =~= was + b@);
        }
        i += 1;
    }
    assert(data@.take(i as int) =~= data@);
    out
}

/// Equal bytes are of one algorithm.
pub(crate) proof fn lemma_algo_once(a: Seq<u64>, b: Seq<u64>)
    requires
        a.len() == b.len(),
        joined(a, each_le()) == joined(b, each_le()),
    ensures
        a == b,
{
    let (f, ok) = (each_le(), |x: u64| true);
    assert(delimits(f, ok)) by {
        reveal(delimits);
        assert forall|p: u64, q: u64, x: Seq<u8>, y: Seq<u8>|
            #![trigger f(p) + x, f(q) + y]
            f(p) + x == f(q) + y implies p == q && x == y by {
            lemma_number_once(p, q, x, y);
        }
    }
    let none = Seq::<u8>::empty();
    assert(joined(a, f) + none =~= joined(a, f) && joined(b, f) + none =~= joined(b, f));
    lemma_joined_once(a, b, f, ok, none, none);
}

// ---------------------------------------------------------------- The bytes, written
fn put_word(w: &KeyWord, out: &mut Vec<u8>)
    ensures
        final(out)@ == old(out)@ + word_bytes(w.said()) && word_fits(w.said()),
{
    let ghost was = out@;
    match w {
        KeyWord::Nat(n) => {
            out.push(0);
            put_number(*n, out);
        },
        KeyWord::Int(i) => {
            out.push(1);
            let i = *i;
            let n = if i >= 0 {
                i as u64
            } else {
                u64::MAX - (-(i + 1)) as u64
            };
            assert(n == unsigned(i));
            put_number(n, out);
        },
        KeyWord::Text(t) => {
            out.push(2);
            put_part(t.as_slice(), out);
        },
        KeyWord::Bytes(b) => {
            out.push(3);
            put_part(b.as_slice(), out);
        },
        KeyWord::Absent => out.push(4),
    }
    assert(out@ =~= was + word_bytes(w.said()));
}

fn launch_bytes(code: &[u8; 32], key: &LaunchKey) -> (r: Vec<u8>)
    ensures
        r@ == launch_said(code@, key.kind@, key.said()),
        launch_fits(code@, key.kind@, key.said()),
{
    let mut out: Vec<u8> = Vec::new();
    let kind = key.kind.as_str().as_bytes();
    put_part("coral/launch/1".as_bytes(), &mut out);
    put_part(code.as_slice(), &mut out);
    put_part(kind, &mut out);
    put_number(key.words.len() as u64, &mut out);
    let ghost (ws, f) = (key.said(), each_word());
    let ghost (p, q, u) = (
        part(encode_utf8("coral/launch/1"@)),
        part(code@),
        part(encode_utf8(key.kind@)),
    );
    let ghost n = spec_u64_to_le_bytes(ws.len() as u64);
    let ghost head = p + q + u + n;
    assert(out@ == head) by {
        assert(Seq::<u8>::empty() + p =~= p);
    }
    let mut i: usize = 0;
    proof {
        lemma_joined_from(ws, f);
        assert(out@ =~= head + joined(ws.take(0), f));
    }
    while i < key.words.len()
        invariant
            i <= ws.len(),
            ws == key.said() && f == each_word(),
            out@ == head + joined(ws.take(i as int), f),
            forall|j: int| 0 <= j < i ==> word_fits(#[trigger] ws[j]),
        decreases ws.len() - i,
    {
        put_word(&key.words[i], &mut out);
        proof {
            assert(ws[i as int] == key.words@[i as int].said());
            lemma_joined_more(ws, i as int, f);
            assert(out@ =~= head + joined(ws.take(i + 1), f));
        }
        i += 1;
    }
    proof {
        assert(ws.take(i as int) =~= ws);
        let w = joined(ws, f);
        lemma_regroup(p + q + u, n, w);
        lemma_regroup(p + q, u, n + w);
        lemma_regroup(p, q, u + (n + w));
    }
    out
}

/// **The digest of a launch**, which a plan holds as `Launch.digest`: the SHA-256 of the bytes that
/// encode its code and how it is launched.
#[must_use]
pub fn launch_digest(code: &[u8; 32], key: &LaunchKey) -> (r: [u8; 32])
    ensures
        r@ == spec_sha256(launch_said(code@, key.kind@, key.said())),
        launch_fits(code@, key.kind@, key.said()),
{
    sha256(launch_bytes(code, key).as_slice())
}

} // verus!
#[cfg(test)]
mod tests;
