//! **A list's characters say the list** (`lemma_listed`), and so a type's its element and its
//! lengths (`lemma_type`). No item has a comma, no element an `x`.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::{cut::*, numbers::*};
use vstd::prelude::*;

verus! {

/// A character of a word: a letter, a digit, `_`, `%`, `#`, `<` or `>`. Names of values and types
/// are words, and a line's other signs are none.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn in_word(c: char) -> bool {
    'a' <= c <= 'z' || 'A' <= c <= 'Z' || '0' <= c <= '9' || c == '_' || c == '%' || c == '#' || c
        == '<' || c == '>'
}

/// A list of texts: how many there are, and each by its place.
pub ghost struct TextList {
    /// How many.
    pub many: nat,
    /// The text at a place.
    pub get: spec_fn(int) -> Seq<char>,
}

impl TextList {
    /// All of them, with a comma and a space between.
    // verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
    pub open spec fn text(self) -> Seq<char> {
        listed(Seq::new(self.many, self.get))
    }

    /// The list without its last text.
    // verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
    pub open spec fn front(self) -> TextList {
        TextList { many: (self.many - 1) as nat, get: self.get }
    }

    /// The last one.
    // verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
    pub open spec fn last(self) -> Seq<char> {
        (self.get)(self.many - 1)
    }
}

/// The two lists have the same texts.
#[verifier::opaque]
pub open spec fn one_list(a: TextList, b: TextList) -> bool {
    a.many == b.many && forall|i: int| 0 <= i < a.many ==> #[trigger] (a.get)(i) == (b.get)(i)
}

/// Each text is a word of one character at least.
#[verifier::opaque]
pub open spec fn all_words(z: TextList) -> bool {
    forall|i: int|
        0 <= i < z.many ==> (#[trigger] (z.get)(i)).len() >= 1 && made_of(
            (z.get)(i),
            |c: char| in_word(c),
        )
}

/// Each text has a character at least, and none is a comma.
#[verifier::opaque]
pub open spec fn all_items(z: TextList) -> bool {
    forall|i: int|
        0 <= i < z.many ==> (#[trigger] (z.get)(i)).len() >= 1 && made_of(
            (z.get)(i),
            |c: char| c != ',',
        )
}

/// Words are such.
pub proof fn lemma_words_are_items(z: TextList)
    requires
        all_words(z),
    ensures
        all_items(z),
{
    reveal(all_words);
    reveal(all_items);
    assert forall|i: int| 0 <= i < z.many implies (#[trigger] (z.get)(i)).len() >= 1 && made_of(
        (z.get)(i),
        |c: char| c != ',',
    ) by {
        lemma_made_of_more((z.get)(i), |c: char| in_word(c), |c: char| c != ',');
    }
}

/// Each text is made of characters of `q`.
#[verifier::opaque]
pub open spec fn all_made_of(z: TextList, q: spec_fn(char) -> bool) -> bool {
    forall|i: int| 0 <= i < z.many ==> made_of(#[trigger] (z.get)(i), q)
}

/// The characters of a list: those of the list without its last text, and that one.
proof fn lemma_text_of_list(z: TextList)
    ensures
        z.many == 0 ==> z.text() == ""@,
        z.many == 1 ==> z.text() == z.last(),
        z.many > 1 ==> z.text() == z.front().text() + ", "@ + z.last(),
{
    let items = Seq::new(z.many, z.get);
    if z.many > 1 {
        let f = z.front();
        assert(items.drop_last() =~= Seq::new(f.many, f.get));
        assert(items.last() == z.last());
    }
}

/// A list of such texts is made of `q` too, if a comma and a space are.
pub proof fn lemma_listed_of(z: TextList, q: spec_fn(char) -> bool)
    requires
        all_made_of(z, q),
        q(',') && q(' '),
    ensures
        made_of(z.text(), q),
    decreases z.many,
{
    reveal(all_made_of);
    reveal_strlit("");
    reveal_strlit(", ");
    lemma_text_of_list(z);
    if z.many == 0 {
        reveal(made_of);
    } else {
        assert(made_of((z.get)(z.many - 1), q));
        if z.many > 1 {
            let f = z.front();
            assert(all_made_of(f, q));
            lemma_listed_of(f, q);
            assert(made_of(", "@, q)) by {
                reveal(made_of);
            }
            lemma_made_of_both(f.text(), ", "@, q);
            lemma_made_of_both(f.text() + ", "@, z.last(), q);
        }
    }
}

/// A list has a character where it has an item.
pub proof fn lemma_listed_empty(z: TextList)
    requires
        all_items(z),
    ensures
        z.text().len() == 0 <==> z.many == 0,
{
    reveal(all_items);
    reveal_strlit("");
    reveal_strlit(", ");
    lemma_text_of_list(z);
    if z.many == 1 {
        assert((z.get)(0).len() >= 1);
    }
}

/// The characters of a list of words.
pub proof fn lemma_listed_is(z: TextList)
    requires
        all_words(z),
    ensures
        made_of(z.text(), |c: char| in_word(c) || c == ',' || c == ' '),
        z.text().len() == 0 <==> z.many == 0,
{
    let q = |c: char| in_word(c) || c == ',' || c == ' ';
    lemma_words_are_items(z);
    lemma_listed_empty(z);
    assert(all_made_of(z, q)) by {
        reveal(all_made_of);
        reveal(all_words);
        assert forall|i: int| 0 <= i < z.many implies made_of(#[trigger] (z.get)(i), q) by {
            lemma_made_of_more((z.get)(i), |c: char| in_word(c), q);
        }
    }
    lemma_listed_of(z, q);
}

/// Two lists that end in one text and are the same before it are the same.
proof fn lemma_one_more(a: TextList, b: TextList)
    requires
        a.many > 1 && b.many > 1,
        one_list(a.front(), b.front()),
        a.last() == b.last(),
    ensures
        one_list(a, b),
{
    reveal(one_list);
    let (f, g) = (a.front(), b.front());
    assert forall|i: int| 0 <= i < a.many implies #[trigger] (a.get)(i) == (b.get)(i) by {
        if i < f.many {
            assert((f.get)(i) == (g.get)(i));
        }
    }
}

/// **The same characters, the same list.**
pub proof fn lemma_listed(a: TextList, b: TextList)
    requires
        all_items(a) && all_items(b),
        a.text() == b.text(),
    ensures
        one_list(a, b),
    decreases a.many,
{
    lemma_listed_empty(a);
    lemma_listed_empty(b);
    if a.many == 0 || b.many == 0 {
        reveal(one_list);
    } else {
        let p = |c: char| c != ',';
        let (x, y) = (before_last(a), before_last(b));
        lemma_last_item(a);
        lemma_last_item(b);
        lemma_from(x, last_item(a), y, last_item(b), p);
        // Of a list of more than one the last item has a space in front.
        assert(a.many == 1 <==> b.many == 1);
        if a.many > 1 {
            let (f, g) = (a.front(), b.front());
            lemma_behind(seq![' '], a.last(), b.last());
            assert(x.drop_last() =~= f.text());
            assert(y.drop_last() =~= g.text());
            assert(all_items(f) && all_items(g)) by {
                reveal(all_items);
            }
            lemma_listed(f, g);
            lemma_one_more(a, b);
        } else {
            reveal(one_list);
        }
    }
}

/// All of a list up to its last comma, that one too.
spec fn before_last(z: TextList) -> Seq<char> {
    if z.many <= 1 {
        Seq::empty()
    } else {
        z.front().text().push(',')
    }
}

/// What stands behind the last comma.
spec fn last_item(z: TextList) -> Seq<char> {
    if z.many <= 1 {
        z.last()
    } else {
        seq![' '] + z.last()
    }
}

/// A list is the two, and the second has no comma.
proof fn lemma_last_item(z: TextList)
    requires
        all_items(z) && z.many >= 1,
    ensures
        z.text() == before_last(z) + last_item(z),
        made_of(last_item(z), |c: char| c != ','),
{
    let (s, t) = (z.last(), last_item(z));
    assert(made_of(s, |c: char| c != ',')) by {
        reveal(all_items);
        assert((z.get)(z.many - 1) == s);
    }
    lemma_text_of_list(z);
    reveal(made_of);
    reveal_strlit(", ");
    assert forall|i: int| 0 <= i < t.len() implies (#[trigger] t[i]) != ',' by {
        if z.many > 1 && i > 0 {
            assert(t[i] == s[i - 1]);
        }
    }
    assert(z.text() =~= before_last(z) + t);
}

// ---------------------------------------------------------------- Numbers in a list
/// The numbers' texts.
spec fn number_list(ns: Seq<nat>) -> TextList {
    TextList { many: ns.len(), get: |i: int| decimal(ns[i]) }
}

/// Their characters, and they are words.
proof fn lemma_number_list(ns: Seq<nat>)
    ensures
        number_list(ns).text() == numbers(ns),
        all_words(number_list(ns)),
{
    let z = number_list(ns);
    assert(ns.map_values(|n: nat| decimal(n)) =~= Seq::new(z.many, z.get));
    reveal(all_words);
    assert forall|i: int| 0 <= i < z.many implies (#[trigger] (z.get)(i)).len() >= 1 && made_of(
        (z.get)(i),
        |c: char| in_word(c),
    ) by {
        lemma_decimal_is(ns[i]);
        lemma_made_of_more(decimal(ns[i]), |c: char| is_digit(c), |c: char| in_word(c));
    }
}

/// The characters of a list of numbers.
pub proof fn lemma_numbers_is(ns: Seq<nat>)
    ensures
        numbers(ns).len() == 0 <==> ns.len() == 0,
        made_of(numbers(ns), |c: char| is_digit(c) || c == ',' || c == ' '),
{
    let z = number_list(ns);
    let q = |c: char| is_digit(c) || c == ',' || c == ' ';
    lemma_number_list(ns);
    lemma_words_are_items(z);
    lemma_listed_empty(z);
    assert(all_made_of(z, q)) by {
        reveal(all_made_of);
        assert forall|i: int| 0 <= i < z.many implies made_of(#[trigger] (z.get)(i), q) by {
            lemma_decimal_is(ns[i]);
            lemma_made_of_more(decimal(ns[i]), |c: char| is_digit(c), q);
        }
    }
    lemma_listed_of(z, q);
}

/// **The same characters, the same numbers.**
pub proof fn lemma_numbers(a: Seq<nat>, b: Seq<nat>)
    requires
        numbers(a) == numbers(b),
    ensures
        a == b,
{
    let (s, t) = (number_list(a), number_list(b));
    lemma_number_list(a);
    lemma_number_list(b);
    lemma_words_are_items(s);
    lemma_words_are_items(t);
    lemma_listed(s, t);
    reveal(one_list);
    assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
        assert((s.get)(i) == (t.get)(i));
        lemma_decimal(a[i], b[i]);
    }
    assert(a =~= b);
}

/// The same, of two that have numbers.
proof fn lemma_some_numbers(a: Seq<nat>, x: Seq<char>, b: Seq<nat>, y: Seq<char>)
    requires
        a.len() > 0 && b.len() > 0,
        number_array(a) + x == number_array(b) + y,
    ensures
        a == b,
        x == y,
{
    let (l, r) = ("array<i64: "@, ">"@);
    lemma_numbers_is(a);
    lemma_numbers_is(b);
    lemma_right_4(l, numbers(a), r, x);
    lemma_right_4(l, numbers(b), r, y);
    lemma_behind(l, numbers(a) + (r + x), numbers(b) + (r + y));
    assert(r.len() > 0 && r[0] == '>') by {
        reveal_strlit(">");
    }
    lemma_first(r, x);
    lemma_first(r, y);
    lemma_until(
        numbers(a),
        r + x,
        numbers(b),
        r + y,
        |c: char| is_digit(c) || c == ',' || c == ' ',
    );
    lemma_behind(r, x, y);
    lemma_numbers(a, b);
}

/// **Two attributes of numbers, each with what follows**: the same numbers, the same rest.
pub proof fn lemma_number_array(a: Seq<nat>, x: Seq<char>, b: Seq<nat>, y: Seq<char>)
    requires
        number_array(a) + x == number_array(b) + y,
    ensures
        a == b,
        x == y,
{
    reveal_strlit("array<i64>");
    reveal_strlit("array<i64: ");
    reveal_strlit(">");
    let (s, t) = (number_array(a) + x, number_array(b) + y);
    if a.len() == 0 && b.len() == 0 {
        lemma_behind("array<i64>"@, x, y);
        assert(a =~= b);
    } else if a.len() == 0 {
        assert(s[9] == '>' && t[9] == ':');
    } else if b.len() == 0 {
        assert(s[9] == ':' && t[9] == '>');
    } else {
        lemma_some_numbers(a, x, b, y);
    }
}

// ---------------------------------------------------------------- Types
/// What tells the elements apart: how many characters, the first, and the last but one.
spec fn element_mark(e: Element) -> (nat, char, char) {
    match e {
        Element::Bool => (2, 'i', '1'),
        Element::I8 => (2, 'i', '8'),
        Element::I32 => (3, 'i', '3'),
        Element::I64 => (3, 'i', '6'),
        Element::U8 => (3, 'u', 'i'),
        Element::U16 => (4, 'u', '1'),
        Element::U32 => (4, 'u', '3'),
        Element::Bf16 => (4, 'b', '1'),
        Element::F16 => (3, 'f', '1'),
        Element::F32 => (3, 'f', '3'),
        Element::F8E4M3Fn => (8, 'f', 'F'),
    }
}

/// The word for an element: its mark, and no `x` in it.
proof fn lemma_element_is(e: Element)
    ensures
        ({
            let s = element_text(e);
            &&& (
                s.len(),
                s[0],
                if s.len() == 2 {
                    s[1]
                } else {
                    s[s.len() - 2]
                },
            ) == element_mark(e)
            &&& made_of(s, |c: char| in_word(c) && c != 'x' && c != '>' && c != '<')
        }),
{
    reveal(element_text);
    reveal(made_of);
    reveal_strlit("i1");
    reveal_strlit("i8");
    reveal_strlit("i32");
    reveal_strlit("i64");
    reveal_strlit("ui8");
    reveal_strlit("ui16");
    reveal_strlit("ui32");
    reveal_strlit("bf16");
    reveal_strlit("f16");
    reveal_strlit("f32");
    reveal_strlit("f8E4M3FN");
    let s = element_text(e);
    let p = |c: char| in_word(c) && c != 'x' && c != '>' && c != '<';
    assert(s.len() >= 1 ==> p(s[0]));
    assert(s.len() >= 2 ==> p(s[1]));
    assert(s.len() >= 3 ==> p(s[2]));
    assert(s.len() >= 4 ==> p(s[3]));
    assert(s.len() >= 5 ==> p(s[4]) && p(s[5]) && p(s[6]) && p(s[7]));
    assert forall|i: int| 0 <= i < s.len() implies p(#[trigger] s[i]) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6 || i == 7);
    }
}

/// **The same word, the same element.**
pub proof fn lemma_element(e: Element, f: Element)
    requires
        element_text(e) == element_text(f),
    ensures
        e == f,
{
    reveal(element_text);
    lemma_element_is(e);
    lemma_element_is(f);
}

/// The characters of lengths: digits and `x`, one of these at the end.
proof fn lemma_lengths_is(s: Seq<u64>)
    ensures
        made_of(lengths_text(s), |c: char| is_digit(c) || c == 'x'),
        s.len() == 0 <==> lengths_text(s).len() == 0,
        s.len() > 0 ==> lengths_text(s).last() == 'x',
    decreases s.len(),
{
    reveal(made_of);
    reveal_strlit("");
    reveal_strlit("x");
    if s.len() > 0 {
        let front = lengths_text(s.drop_last());
        let d = decimal(s.last() as nat);
        lemma_lengths_is(s.drop_last());
        lemma_decimal_is(s.last() as nat);
        let all = front + d + "x"@;
        assert forall|i: int| 0 <= i < all.len() implies is_digit(#[trigger] all[i]) || all[i]
            == 'x' by {
            if i < front.len() {
                assert(all[i] == front[i]);
            } else if i < front.len() + d.len() {
                assert(all[i] == d[i - front.len()]);
            }
        }
    }
}

/// **The same characters, the same lengths.**
proof fn lemma_lengths(s: Seq<u64>, t: Seq<u64>)
    requires
        lengths_text(s) == lengths_text(t),
    ensures
        s == t,
    decreases s.len(),
{
    lemma_lengths_is(s);
    lemma_lengths_is(t);
    reveal_strlit("x");
    if s.len() == 0 || t.len() == 0 {
        assert(s =~= t);
    } else {
        let (f, g) = (s.drop_last(), t.drop_last());
        let (x, y) = (lengths_text(f), lengths_text(g));
        let (n, m) = (s.last() as nat, t.last() as nat);
        lemma_lengths_is(f);
        lemma_lengths_is(g);
        lemma_decimal_is(n);
        lemma_decimal_is(m);
        assert(lengths_text(s).drop_last() =~= x + decimal(n));
        assert(lengths_text(t).drop_last() =~= y + decimal(m));
        lemma_from(x, decimal(n), y, decimal(m), |c: char| is_digit(c));
        lemma_decimal(n, m);
        lemma_lengths(f, g);
        assert(s =~= f.push(s.last()));
        assert(t =~= g.push(t.last()));
    }
}

/// What stands between the two signs of a type.
spec fn inner(t: Ty) -> Seq<char> {
    lengths_text(t.shape) + element_text(t.element)
}

/// Its characters: words, and no `>`.
proof fn lemma_inner_is(t: Ty)
    ensures
        made_of(inner(t), |c: char| in_word(c) && c != '>'),
        type_text(t) == "tensor<"@ + (inner(t) + ">"@),
{
    reveal(element_text);
    lemma_lengths_is(t.shape);
    lemma_element_is(t.element);
    let p = |c: char| in_word(c) && c != '>';
    lemma_made_of_more(lengths_text(t.shape), |c: char| is_digit(c) || c == 'x', p);
    lemma_made_of_more(
        element_text(t.element),
        |c: char| in_word(c) && c != 'x' && c != '>' && c != '<',
        p,
    );
    lemma_made_of_both(lengths_text(t.shape), element_text(t.element), p);
    assert(type_text(t) =~= "tensor<"@ + (inner(t) + ">"@));
}

/// A type is a word.
pub proof fn lemma_type_is(t: Ty)
    ensures
        type_text(t).len() >= 1,
        made_of(type_text(t), |c: char| in_word(c)),
{
    let p = |c: char| in_word(c);
    reveal_strlit("tensor<");
    reveal_strlit(">");
    lemma_inner_is(t);
    lemma_made_of_more(inner(t), |c: char| in_word(c) && c != '>', p);
    let head = "tensor<"@;
    assert(made_of(head, p) && made_of(">"@, p)) by {
        reveal(made_of);
        assert(p(head[0]) && p(head[1]) && p(head[2]) && p(head[3]) && p(head[4]) && p(head[5])
            && p(head[6]));
        assert forall|i: int| 0 <= i < head.len() implies p(#[trigger] head[i]) by {
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6);
        }
    }
    lemma_made_of_both(inner(t), ">"@, p);
    lemma_made_of_both(head, inner(t) + ">"@, p);
}

/// **Two types, each with what follows**: the same type, the same rest.
pub proof fn lemma_type(t: Ty, x: Seq<char>, u: Ty, y: Seq<char>)
    requires
        type_text(t) + x == type_text(u) + y,
    ensures
        t == u,
        x == y,
{
    reveal(element_text);
    let p = |c: char| in_word(c) && c != '>';
    reveal_strlit(">");
    lemma_inner_is(t);
    lemma_inner_is(u);
    assert(type_text(t) + x =~= "tensor<"@ + (inner(t) + (">"@ + x)));
    assert(type_text(u) + y =~= "tensor<"@ + (inner(u) + (">"@ + y)));
    lemma_behind("tensor<"@, inner(t) + (">"@ + x), inner(u) + (">"@ + y));
    assert((">"@ + x)[0] == '>' && (">"@ + y)[0] == '>');
    lemma_until(inner(t), ">"@ + x, inner(u), ">"@ + y, p);
    lemma_behind(">"@, x, y);
    lemma_lengths_is(t.shape);
    lemma_lengths_is(u.shape);
    lemma_element_is(t.element);
    lemma_element_is(u.element);
    let q = |c: char| c != 'x';
    let r = |c: char| in_word(c) && c != 'x' && c != '>' && c != '<';
    lemma_made_of_more(element_text(t.element), r, q);
    lemma_made_of_more(element_text(u.element), r, q);
    lemma_from(
        lengths_text(t.shape),
        element_text(t.element),
        lengths_text(u.shape),
        element_text(u.element),
        q,
    );
    lemma_element(t.element, u.element);
    lemma_lengths(t.shape, u.shape);
}

/// The types' texts.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn type_list(ts: Seq<Ty>) -> TextList {
    TextList { many: ts.len(), get: |i: int| type_text(ts[i]) }
}

/// Their characters, and they are words.
pub proof fn lemma_type_list(ts: Seq<Ty>)
    ensures
        type_list(ts).text() == types_text(ts),
        all_words(type_list(ts)),
{
    let z = type_list(ts);
    assert(ts.map_values(|t: Ty| type_text(t)) =~= Seq::new(z.many, z.get));
    reveal(all_words);
    assert forall|i: int| 0 <= i < z.many implies (#[trigger] (z.get)(i)).len() >= 1 && made_of(
        (z.get)(i),
        |c: char| in_word(c),
    ) by {
        lemma_type_is(ts[i]);
    }
}

/// **The same characters, the same types.**
pub proof fn lemma_types(a: Seq<Ty>, b: Seq<Ty>)
    requires
        types_text(a) == types_text(b),
    ensures
        a == b,
{
    let (s, t) = (type_list(a), type_list(b));
    lemma_type_list(a);
    lemma_type_list(b);
    lemma_words_are_items(s);
    lemma_words_are_items(t);
    lemma_listed(s, t);
    reveal(one_list);
    assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
        assert((s.get)(i) == (t.get)(i));
        assert(type_text(a[i]) + Seq::<char>::empty() =~= type_text(b[i]) + Seq::<char>::empty());
        lemma_type(a[i], Seq::empty(), b[i], Seq::empty());
    }
    assert(a =~= b);
}

} // verus!
