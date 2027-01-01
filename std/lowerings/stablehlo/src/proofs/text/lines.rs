//! **A step's line says the step** (`lemma_step`), if the steps before it are known: what it reads,
//! which operation it is and what types it gives. The line is read from its front.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Fold, Instruction, Module, Operation};
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::lines::is_abbreviation;
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
use crate::meaning::text::LineText;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
use crate::proofs::text::lists::TextList;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::{cut::*, lists::*, names::*, numbers::*, operation_names::*, operations::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Short words
/// The number that a fold starts from has no `>` in its characters.
proof fn lemma_neutral_is(f: Fold, e: Element)
    ensures
        made_of(neutral_text(f, e), |c: char| c != '>'),
{
    reveal(neutral_text);
    let p = |c: char| c != '>';
    reveal_with_fuel(made_from, 21);
    reveal_strlit("false");
    reveal_strlit("true");
    reveal_strlit("-128");
    reveal_strlit("127");
    reveal_strlit("0");
    reveal_strlit("255");
    reveal_strlit("65535");
    reveal_strlit("0.0e0");
    reveal_strlit("0xFF80");
    reveal_strlit("0x7F80");
    reveal_strlit("0xFC00");
    reveal_strlit("0x7C00");
    reveal_strlit("0xFE");
    reveal_strlit("0x7E");
    if e is I32 {
        reveal_strlit("-2147483648");
        reveal_strlit("2147483647");
    } else if e is I64 {
        reveal_strlit("-9223372036854775808");
        reveal_strlit("9223372036854775807");
    } else if e is U32 {
        reveal_strlit("4294967295");
    } else if e is F32 {
        reveal_strlit("0xFF800000");
        reveal_strlit("0x7F800000");
    }
    lemma_made(neutral_text(f, e), p);
}

/// The word for a fold has no quotation mark.
proof fn lemma_fold_is(f: Fold)
    ensures
        made_of(fold_text(f), |c: char| c != '"'),
{
    let p = |c: char| c != '"';
    reveal_with_fuel(made_from, 8);
    reveal_strlit("add");
    reveal_strlit("maximum");
    reveal_strlit("minimum");
    lemma_made(fold_text(f), p);
}

/// The same characters, the same fold.
proof fn lemma_fold(f: Fold, g: Fold)
    requires
        fold_text(f) == fold_text(g),
    ensures
        f == g,
{
    reveal_strlit("add");
    reveal_strlit("maximum");
    reveal_strlit("minimum");
    let (s, t) = (fold_text(f), fold_text(g));
    assert(s.len() == t.len());
    assert(s[1] == t[1]);
}

// ---------------------------------------------------------------- The parts of a line
/// A line of a step, in its parts from the front.
pub ghost struct StepLineParts {
    /// How many results.
    pub many: nat,
    /// The operation.
    pub op: LineText,
    /// The names of what it reads, and of a reduction the number that it starts from.
    pub reads: TextList,
    /// Their types.
    pub takes: TextList,
    /// The types of its results.
    pub to: Seq<Ty>,
}

/// How many results, where it is not one.
pub(crate) closed spec fn many_text(many: nat) -> Seq<char> {
    if many == 1 {
        ""@
    } else {
        ":"@ + decimal(many)
    }
}

/// The attributes with their signs, if there are any.
pub(crate) closed spec fn attributes_text(s: Seq<char>) -> Seq<char> {
    if s.len() == 0 {
        ""@
    } else {
        " <{"@ + s + "}>"@
    }
}

/// The region, if there is one.
pub(crate) closed spec fn region_text(s: Seq<char>) -> Seq<char> {
    if s.len() == 0 {
        ""@
    } else {
        " "@ + s
    }
}

/// The types of the results.
pub(crate) closed spec fn results_text(to: Seq<Ty>) -> Seq<char> {
    if to.len() == 1 {
        type_text(to[0])
    } else {
        "("@ + types_text(to) + ")"@
    }
}

/// The line, from behind the region on, and `x` after it.
pub(crate) closed spec fn tail_text(z: StepLineParts, x: Seq<char>) -> Seq<char> {
    " : ("@ + (z.takes.text() + (") -> "@ + (results_text(z.to) + ("\n"@ + x))))
}

/// The line, from behind its number on, and `x` after it.
pub(crate) closed spec fn line_text(z: StepLineParts, x: Seq<char>) -> Seq<char> {
    many_text(z.many) + (" = \""@ + (z.op.name + ("\"("@ + (z.reads.text() + (")"@ + (
    attributes_text(z.op.attributes) + (region_text(z.op.region) + tail_text(z, x))))))))
}

/// The types of the values before step `at`.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn types_at(m: Module, at: int) -> Seq<Ty> {
    types_made(specs(m.inputs@), m.steps@.take(at))
}

/// The names of what step `at` reads, and of a reduction the number that it starts from.
spec fn names_read(m: Module, at: int) -> TextList {
    let s = m.steps@[at];
    let (names, n) = (names_made(m.inputs@.len(), m.steps@.take(at)), s.operands@.len());
    TextList {
        many: if s.op is Reduce {
            n + 1
        } else {
            n
        },
        get: |j: int|
            if j < n {
                names[s.operands@[j].0 as int]
            } else {
                "%i"@ + decimal(at as nat)
            },
    }
}

/// The types `xs` of what a step reads, and of one that `folds` that of the number.
spec fn types_read(xs: Seq<Ty>, folds: bool) -> TextList {
    TextList {
        many: if folds {
            xs.len() + 1
        } else {
            xs.len()
        },
        get: |j: int|
            if j < xs.len() {
                type_text(xs[j])
            } else {
                one_text(xs[0].element)
            },
    }
}

/// The parts of step `at`.
pub(crate) closed spec fn parts_at(m: Module, at: int) -> StepLineParts {
    let s = m.steps@[at];
    let xs = picked(types_at(m, at), s.operands@);
    let to = specs(s.results@);
    StepLineParts {
        many: to.len(),
        op: operation_text(m, s.op, xs, to[0]),
        reads: names_read(m, at),
        takes: types_read(xs, s.op is Reduce),
        to,
    }
}

/// What a reduction's first line says behind its number, and `x` after it.
pub(crate) closed spec fn start_text(f: Fold, e: Element, x: Seq<char>) -> Seq<char> {
    " = \"stablehlo.constant\"() <{value = dense<"@ + (neutral_text(f, e) + ("> : "@ + (one_text(e)
        + ("}> : () -> "@ + (one_text(e) + ("\n"@ + x))))))
}

/// A reduction's first line, `x` behind it.
proof fn lemma_start_line(n: Seq<char>, f: Fold, e: Element, x: Seq<char>)
    ensures
        ({
            let t = one_text(e);
            "  %i"@ + n + " = \"stablehlo.constant\"() <{value = dense<"@ + neutral_text(f, e)
                + "> : "@ + t + "}> : () -> "@ + t + "\n"@ + x == "  %i"@ + (n + start_text(
                f,
                e,
                x,
            ))
        }),
{
    reveal(neutral_text);
    let t = one_text(e);
    let back = "}> : () -> "@ + (t + ("\n"@ + x));
    lemma_right_7(
        "  %i"@,
        n,
        " = \"stablehlo.constant\"() <{value = dense<"@,
        neutral_text(f, e),
        "> : "@,
        t,
        back,
    );
    let front = "  %i"@ + n + " = \"stablehlo.constant\"() <{value = dense<"@ + neutral_text(f, e)
        + "> : "@ + t;
    lemma_right_5(front, "}> : () -> "@, t, "\n"@, x);
}

/// A line's parts, `first` in front and `x` behind.
proof fn lemma_line_parts(first: Seq<char>, n: Seq<char>, z: StepLineParts, x: Seq<char>)
    ensures
        first + "  %v"@ + n + many_text(z.many) + " = \""@ + z.op.name + "\"("@ + z.reads.text()
            + ")"@ + attributes_text(z.op.attributes) + region_text(z.op.region) + " : ("@
            + z.takes.text() + ") -> "@ + results_text(z.to) + "\n"@ + x == first + ("  %v"@ + (n
            + line_text(z, x))),
{
    let back = "\"("@ + (z.reads.text() + (")"@ + (attributes_text(z.op.attributes) + (region_text(
        z.op.region,
    ) + (" : ("@ + (z.takes.text() + (") -> "@ + (results_text(z.to) + ("\n"@ + x)))))))));
    lemma_right_7(first, "  %v"@, n, many_text(z.many), " = \""@, z.op.name, back);
    let front = first + "  %v"@ + n + many_text(z.many) + " = \""@ + z.op.name;
    let back = " : ("@ + (z.takes.text() + (") -> "@ + (results_text(z.to) + ("\n"@ + x))));
    lemma_right_7(
        front,
        "\"("@,
        z.reads.text(),
        ")"@,
        attributes_text(z.op.attributes),
        region_text(z.op.region),
        back,
    );
    let front = front + "\"("@ + z.reads.text() + ")"@ + attributes_text(z.op.attributes)
        + region_text(z.op.region);
    lemma_right_7(front, " : ("@, z.takes.text(), ") -> "@, results_text(z.to), "\n"@, x);
}

/// The two lists as `step_text` has them.
proof fn lemma_lists_of_line(m: Module, at: int)
    ensures
        ({
            let (s, z) = (m.steps@[at], parts_at(m, at));
            let xs = picked(types_at(m, at), s.operands@);
            let given = picked(names_made(m.inputs@.len(), m.steps@.take(at)), s.operands@);
            let texts = xs.map_values(|t: Ty| type_text(t));
            &&& z.reads.text() == listed(
                if s.op is Reduce {
                    given.push("%i"@ + decimal(at as nat))
                } else {
                    given
                },
            )
            &&& z.takes.text() == listed(
                if s.op is Reduce {
                    texts.push(one_text(xs[0].element))
                } else {
                    texts
                },
            )
        }),
{
    reveal(names_made);
    let (s, z) = (m.steps@[at], parts_at(m, at));
    let xs = picked(types_at(m, at), s.operands@);
    let given = picked(names_made(m.inputs@.len(), m.steps@.take(at)), s.operands@);
    let texts = xs.map_values(|t: Ty| type_text(t));
    let (r, t) = (Seq::new(z.reads.many, z.reads.get), Seq::new(z.takes.many, z.takes.get));
    if s.op is Reduce {
        assert(r =~= given.push("%i"@ + decimal(at as nat)));
        assert(t =~= texts.push(one_text(xs[0].element)));
    } else {
        assert(r =~= given);
        assert(t =~= texts);
    }
}

/// A step's text is its number and its parts, behind a reduction's first line.
pub(crate) proof fn lemma_line(m: Module, at: int, x: Seq<char>)
    ensures
        ({
            let (n, op) = (decimal(at as nat), m.steps@[at].op);
            let line = "  %v"@ + (n + line_text(parts_at(m, at), x));
            step_text(m, at) + x == if op is Reduce {
                "  %i"@ + (n + start_text(
                    op->fold,
                    picked(types_at(m, at), m.steps@[at].operands@)[0].element,
                    line,
                ))
            } else {
                line
            }
        }),
{
    reveal(neutral_text);
    reveal(step_text);
    lemma_lists_of_line(m, at);
    let (n, op, z) = (decimal(at as nat), m.steps@[at].op, parts_at(m, at));
    let line = "  %v"@ + (n + line_text(z, x));
    if op is Reduce {
        let e = picked(types_at(m, at), m.steps@[at].operands@)[0].element;
        let t = one_text(e);
        let first = "  %i"@ + n + " = \"stablehlo.constant\"() <{value = dense<"@ + neutral_text(
            op->fold,
            e,
        ) + "> : "@ + t + "}> : () -> "@ + t + "\n"@;
        lemma_line_parts(first, n, z, x);
        lemma_start_line(n, op->fold, e, line);
    } else {
        lemma_line_parts(""@, n, z, x);
        lemma_nothing_first(line);
    }
}

// ---------------------------------------------------------------- Reading the parts
/// How many results a line says.
proof fn lemma_many(a: nat, x: Seq<char>, b: nat, y: Seq<char>)
    requires
        many_text(a) + (" = \""@ + x) == many_text(b) + (" = \""@ + y),
    ensures
        a == b,
        x == y,
{
    reveal_strlit("");
    reveal_strlit(":");
    reveal_strlit(" = \"");
    let (u, v) = (" = \""@ + x, " = \""@ + y);
    let (s, t) = (many_text(a) + u, many_text(b) + v);
    assert(u[0] == ' ' && v[0] == ' ');
    assert(a == 1 ==> s[0] == ' ');
    assert(b == 1 ==> t[0] == ' ');
    assert(a != 1 ==> s[0] == ':');
    assert(b != 1 ==> t[0] == ':');
    if a != 1 {
        assert(s =~= ":"@ + (decimal(a) + u));
        assert(t =~= ":"@ + (decimal(b) + v));
        lemma_behind(":"@, decimal(a) + u, decimal(b) + v);
        lemma_decimal_then(a, u, b, v);
    } else {
        assert(s =~= u && t =~= v);
    }
    lemma_behind(" = \""@, x, y);
}

/// Types in parentheses.
proof fn lemma_types_then(a: Seq<Ty>, u: Seq<char>, b: Seq<Ty>, v: Seq<char>)
    requires
        "("@ + types_text(a) + ")"@ + u == "("@ + types_text(b) + ")"@ + v,
    ensures
        a == b,
        u == v,
{
    let p = |c: char| in_word(c) || c == ',' || c == ' ';
    let (s, t) = (types_text(a), types_text(b));
    lemma_right_4("("@, s, ")"@, u);
    lemma_right_4("("@, t, ")"@, v);
    lemma_behind("("@, s + (")"@ + u), t + (")"@ + v));
    lemma_type_list(a);
    lemma_type_list(b);
    lemma_listed_is(type_list(a));
    lemma_listed_is(type_list(b));
    reveal_strlit(")");
    lemma_first(")"@, u);
    lemma_first(")"@, v);
    lemma_until(s, ")"@ + u, t, ")"@ + v, p);
    lemma_behind(")"@, u, v);
    lemma_types(a, b);
}

/// The types of the results that a line says.
proof fn lemma_results(a: Seq<Ty>, x: Seq<char>, b: Seq<Ty>, y: Seq<char>)
    requires
        a.len() == b.len(),
        results_text(a) + ("\n"@ + x) == results_text(b) + ("\n"@ + y),
    ensures
        a == b,
        x == y,
{
    let (u, v) = ("\n"@ + x, "\n"@ + y);
    if a.len() == 1 {
        lemma_type(a[0], u, b[0], v);
        assert(a =~= b);
    } else {
        lemma_types_then(a, u, b, v);
    }
    lemma_behind("\n"@, x, y);
}

/// What stands in a fold's region behind the operation's name, but for its sign.
spec fn fold_rest(t: Seq<char>, x: Seq<char>) -> Seq<char> {
    t + (", "@ + (t + (") -> "@ + (t + ("\n    \"stablehlo.return\"(%c) : ("@ + (t + (
    ") -> ()\n  })"@ + x)))))))
}

/// A fold's region in its parts.
proof fn lemma_folding_parts(op: Seq<char>, e: Element, x: Seq<char>)
    ensures
        ({
            let t = one_text(e);
            folding(op, e) + x == "({\n  ^bb0(%a: "@ + (t + (", %b: "@ + (t + (
            "):\n    %c = \"stablehlo."@ + (op + ("\"(%a, %b) : ("@ + fold_rest(t, x)))))))
        }),
{
    let t = one_text(e);
    let back = "\"(%a, %b) : ("@ + (t + (", "@ + (t + (") -> "@ + (t + (
    "\n    \"stablehlo.return\"(%c) : ("@ + (t + (") -> ()\n  })"@ + x))))))));
    lemma_right_7("({\n  ^bb0(%a: "@, t, ", %b: "@, t, "):\n    %c = \"stablehlo."@, op, back);
    let front = "({\n  ^bb0(%a: "@ + t + ", %b: "@ + t + "):\n    %c = \"stablehlo."@ + op;
    let back = t + ("\n    \"stablehlo.return\"(%c) : ("@ + (t + (") -> ()\n  })"@ + x)));
    lemma_right_7(front, "\"(%a, %b) : ("@, t, ", "@, t, ") -> "@, back);
    let front = front + "\"(%a, %b) : ("@ + t + ", "@ + t + ") -> "@;
    lemma_right_6(front, t, "\n    \"stablehlo.return\"(%c) : ("@, t, ") -> ()\n  })"@, x);
}

/// The region of a fold says which.
proof fn lemma_folding(f: Fold, g: Fold, e: Element, x: Seq<char>, y: Seq<char>)
    requires
        folding(fold_text(f), e) + x == folding(fold_text(g), e) + y,
    ensures
        f == g,
        x == y,
{
    let t = one_text(e);
    let (a, b) = (fold_text(f), fold_text(g));
    let (p, q, r, d) = (
        "({\n  ^bb0(%a: "@,
        ", %b: "@,
        "):\n    %c = \"stablehlo."@,
        "\"(%a, %b) : ("@,
    );
    let (u, v) = (d + fold_rest(t, x), d + fold_rest(t, y));
    lemma_folding_parts(a, e, x);
    lemma_folding_parts(b, e, y);
    lemma_behind(p, t + (q + (t + (r + (a + u)))), t + (q + (t + (r + (b + v)))));
    lemma_behind(t, q + (t + (r + (a + u))), q + (t + (r + (b + v))));
    lemma_behind(q, t + (r + (a + u)), t + (r + (b + v)));
    lemma_behind(t, r + (a + u), r + (b + v));
    lemma_behind(r, a + u, b + v);
    lemma_fold_is(f);
    lemma_fold_is(g);
    assert(d.len() > 0 && d[0] == '"') by {
        reveal_strlit("\"(%a, %b) : (");
    }
    lemma_first(d, fold_rest(t, x));
    lemma_first(d, fold_rest(t, y));
    lemma_until(a, u, b, v, |c: char| c != '"');
    lemma_fold(f, g);
    lemma_behind(d, fold_rest(t, x), fold_rest(t, y));
    lemma_fold_rest(t, x, y);
}

/// What follows a fold's region is the same.
proof fn lemma_fold_rest(t: Seq<char>, x: Seq<char>, y: Seq<char>)
    requires
        fold_rest(t, x) == fold_rest(t, y),
    ensures
        x == y,
{
    let (n, z) = ("\n    \"stablehlo.return\"(%c) : ("@, ") -> ()\n  })"@);
    let (a, b) = (n + (t + (z + x)), n + (t + (z + y)));
    lemma_behind(t, ", "@ + (t + (") -> "@ + (t + a))), ", "@ + (t + (") -> "@ + (t + b))));
    lemma_behind(", "@, t + (") -> "@ + (t + a)), t + (") -> "@ + (t + b)));
    lemma_behind(t, ") -> "@ + (t + a), ") -> "@ + (t + b));
    lemma_behind(") -> "@, t + a, t + b);
    lemma_behind(t, a, b);
    lemma_behind(n, t + (z + x), t + (z + y));
    lemma_behind(t, z + x, z + y);
    lemma_behind(z, x, y);
}

/// The first signs of regions and of what comes behind a line's reads.
proof fn lemma_line_signs()
    ensures
        "({\n  ^bb0(%a: "@.len() > 0 && "({\n  ^bb0(%a: "@[0] == '(',
        "({\n  ^bb0("@.len() > 0 && "({\n  ^bb0("@[0] == '(',
        " : ("@.len() > 1 && " : ("@[0] == ' ' && " : ("@[1] == ':',
        " "@.len() == 1 && " "@[0] == ' ',
        " <{"@.len() > 1 && " <{"@[0] == ' ' && " <{"@[1] == '<',
        "}>"@.len() > 0 && "}>"@[0] == '}',
        ""@.len() == 0,
{
    reveal_strlit("({\n  ^bb0(%a: ");
    reveal_strlit("({\n  ^bb0(");
    reveal_strlit(" : (");
    reveal_strlit(" ");
    reveal_strlit(" <{");
    reveal_strlit("}>");
    reveal_strlit("");
}

/// A fold's region begins with a parenthesis.
proof fn lemma_folding_first(op: Seq<char>, e: Element)
    ensures
        folding(op, e).len() > 0 && folding(op, e)[0] == '(',
{
    let (none, p, t) = (Seq::<char>::empty(), "({\n  ^bb0(%a: "@, one_text(e));
    lemma_line_signs();
    lemma_folding_parts(op, e, none);
    lemma_nothing_behind(folding(op, e));
    lemma_first(
        p,
        t + (", %b: "@ + (t + ("):\n    %c = \"stablehlo."@ + (op + ("\"(%a, %b) : ("@ + fold_rest(
            t,
            none,
        )))))),
    );
}

/// The region that says that the later of two is taken, of elements of type `e`.
#[verifier::opaque]
spec fn put_region(e: Element) -> Seq<char> {
    "({\n  ^bb0(%a: "@ + one_text(e) + ", %b: "@ + one_text(e)
        + "):\n    \"stablehlo.return\"(%b) : ("@ + one_text(e) + ") -> ()\n  })"@
}

/// The region that says that a sort puts the larger first.
#[verifier::opaque]
spec fn sort_region(xs: Seq<Ty>) -> Seq<char> {
    "({\n  ^bb0("@ + listed(Seq::new(xs.len(), |i: int| sorted_pair(i, xs[i].element)))
        + "):\n    %c = \"stablehlo.compare\"(%a0, %b0) <{comparison_direction = #stablehlo<comparison_direction GT>}> : ("@
        + one_text(xs[0].element) + ", "@ + one_text(xs[0].element)
        + ") -> tensor<i1>\n    \"stablehlo.return\"(%c) : (tensor<i1>) -> ()\n  })"@
}

/// The word of the fold that the operation's region has.
spec fn region_word(op: Operation) -> Seq<char> {
    if op is Reduce {
        fold_text(op->fold)
    } else {
        "add"@
    }
}

/// These four kinds have a region.
spec fn has_region(op: Operation) -> bool {
    op is Reduce || op is AllReduce || puts(op) || op is SortDescending
}

/// No other has.
proof fn lemma_no_region(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        !has_region(op),
    ensures
        operation_text(m, op, xs, to).region == ""@,
{
    reveal(operation_text);
}

/// The region of a fold.
proof fn lemma_fold_region(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        op is Reduce || op is AllReduce,
    ensures
        operation_text(m, op, xs, to).region == folding(region_word(op), xs[0].element),
{
    reveal(operation_text);
}

/// That of rows that are put.
proof fn lemma_put_region(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        puts(op),
    ensures
        operation_text(m, op, xs, to).region == put_region(xs[0].element),
{
    reveal(operation_text);
    reveal(put_region);
}

/// That of a sort.
proof fn lemma_sort_region(m: Module, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::SortDescending, xs, to).region == sort_region(xs),
{
    reveal(operation_text);
    reveal(sort_region);
}

/// It begins with a parenthesis.
proof fn lemma_put_first(e: Element)
    ensures
        put_region(e).len() > 0 && put_region(e)[0] == '(',
{
    reveal(put_region);
    lemma_line_signs();
    let t = one_text(e);
    let (a, b, c, d) = (
        "({\n  ^bb0(%a: "@,
        ", %b: "@,
        "):\n    \"stablehlo.return\"(%b) : ("@,
        ") -> ()\n  })"@,
    );
    lemma_right_7(a, t, b, t, c, t, d);
    lemma_first(a, t + (b + (t + (c + (t + d)))));
}

/// So does that of a sort.
proof fn lemma_sort_first(xs: Seq<Ty>)
    ensures
        sort_region(xs).len() > 0 && sort_region(xs)[0] == '(',
{
    reveal(sort_region);
    lemma_line_signs();
    let t = one_text(xs[0].element);
    let l = listed(Seq::new(xs.len(), |i: int| sorted_pair(i, xs[i].element)));
    let (a, b, c) = (
        "({\n  ^bb0("@,
        "):\n    %c = \"stablehlo.compare\"(%a0, %b0) <{comparison_direction = #stablehlo<comparison_direction GT>}> : ("@,
        ") -> tensor<i1>\n    \"stablehlo.return\"(%c) : (tensor<i1>) -> ()\n  })"@,
    );
    lemma_right_7(a, l, b, t, ", "@, t, c);
    lemma_first(a, l + (b + (t + (", "@ + (t + c)))));
}

/// A region begins with a parenthesis.
proof fn lemma_region_first(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    ensures
        ({
            let r = operation_text(m, op, xs, to).region;
            r.len() > 0 ==> r[0] == '('
        }),
{
    if op is Reduce || op is AllReduce {
        lemma_fold_region(m, op, xs, to);
        lemma_folding_first(region_word(op), xs[0].element);
    } else if puts(op) {
        lemma_put_region(m, op, xs, to);
        lemma_put_first(xs[0].element);
    } else if op is SortDescending {
        lemma_sort_region(m, xs, to);
        lemma_sort_first(xs);
    } else {
        lemma_no_region(m, op, xs, to);
        lemma_line_signs();
    }
}

/// What two steps have in common that have one line: they read the same values, give the same
/// types, and are one operation.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn same_step(m: Module, m2: Module, at: int) -> bool {
    let (s, t) = (m.steps@[at], m2.steps@[at]);
    &&& s.operands@ == t.operands@ && specs(s.results@) == specs(t.results@)
    &&& same_operation(m, s.op, m2, t.op, specs(s.results@)[0])
    &&& s.op is Reduce ==> s.op->fold == t.op->fold
}

/// What is known when a step is read: both modules can be written, call one kernel by one name and
/// run on as many chips, and the values before the step are the same.
#[verifier::opaque]
pub open spec fn known_before(m: Module, m2: Module, at: int) -> bool {
    &&& writes(m) && writes(m2) && one_kernel_a_name(m, m2) && m.chips == m2.chips
    &&& 0 <= at < m.steps@.len() && at < m2.steps@.len()
    &&& types_at(m, at) == types_at(m2, at) && names_made(m.inputs@.len(), m.steps@.take(at))
        == names_made(m2.inputs@.len(), m2.steps@.take(at))
    &&& m.inputs@.len() == m2.inputs@.len() && same_results(m.steps@.take(at), m2.steps@.take(at))
}

/// A step that can be written reads values that there are, and so does its operation.
pub(crate) proof fn lemma_step_writes(m: Module, at: int)
    requires
        writes(m),
        0 <= at < m.steps@.len(),
    ensures
        all_there(m.steps@[at].operands@, names_made(m.inputs@.len(), m.steps@.take(at)).len()),
        op_writes(m, m.steps@[at].op, specs(m.steps@[at].results@)[0]),
        !is_abbreviation(m.steps@[at].op),
        names_made(m.inputs@.len(), m.steps@.take(at)).len() == types_at(m, at).len(),
{
    reveal(names_made);
    reveal(op_writes);
    reveal(writes);
    reveal(all_there);
    assert(step_writes(m, at));
    reveal(step_writes);
    let before = m.steps@.take(at);
    assert(same_results(before, before)) by {
        reveal(same_results);
    }
    lemma_same_made(specs(m.inputs@), before, before);
    assert(specs(m.inputs@).len() == m.inputs@.len());
    let s = m.steps@[at];
    if s.op is Constant {
        assert(specs(s.results@)[0] == s.results@[0].spec());
    }
}

/// What a line reads are words.
proof fn lemma_reads_words(m: Module, at: int)
    requires
        writes(m),
        0 <= at < m.steps@.len(),
    ensures
        all_words(parts_at(m, at).reads),
{
    let z = parts_at(m, at).reads;
    let s = m.steps@[at];
    let (k, front) = (m.inputs@.len(), m.steps@.take(at));
    let own = name_list(k, front, s.operands@);
    let n = decimal(at as nat);
    let p = |c: char| in_word(c);
    lemma_step_writes(m, at);
    lemma_picked_words(k, front, s.operands@);
    lemma_decimal_is(at as nat);
    lemma_made_of_more(n, |c: char| is_digit(c), p);
    reveal_strlit("%i");
    assert(made_of("%i"@, p)) by {
        reveal(made_of);
    }
    lemma_made_of_both("%i"@, n, p);
    reveal(all_words);
    assert forall|j: int| 0 <= j < z.many implies (#[trigger] (z.get)(j)).len() >= 1 && made_of(
        (z.get)(j),
        |c: char| in_word(c),
    ) by {
        if j < s.operands@.len() {
            assert((z.get)(j) == (own.get)(j));
        } else {
            assert((z.get)(j) == "%i"@ + n);
        }
    }
}

/// A line from its attributes on, and `x` after it.
spec fn from_attributes(z: StepLineParts, x: Seq<char>) -> Seq<char> {
    attributes_text(z.op.attributes) + (region_text(z.op.region) + tail_text(z, x))
}

/// The name of a step's operation has no quotation mark.
proof fn lemma_name_there(m: Module, at: int)
    requires
        writes(m),
        0 <= at < m.steps@.len(),
    ensures
        made_of(parts_at(m, at).op.name, |c: char| c != '"'),
{
    let s = m.steps@[at];
    lemma_step_writes(m, at);
    lemma_name_is(m, s.op, picked(types_at(m, at), s.operands@), specs(s.results@)[0]);
}

/// Two lines from their numbers on.
proof fn lemma_line_then(a: StepLineParts, x: Seq<char>, b: StepLineParts, y: Seq<char>)
    requires
        line_text(a, x) == line_text(b, y),
        made_of(a.op.name, |c: char| c != '"') && made_of(b.op.name, |c: char| c != '"'),
    ensures
        a.many == b.many && a.op.name == b.op.name,
        a.reads.text() + (")"@ + from_attributes(a, x)) == b.reads.text() + (")"@ + from_attributes(
            b,
            y,
        )),
{
    let (x3, y3) = (
        a.reads.text() + (")"@ + from_attributes(a, x)),
        b.reads.text() + (")"@ + from_attributes(b, y)),
    );
    lemma_many(a.many, a.op.name + ("\"("@ + x3), b.many, b.op.name + ("\"("@ + y3));
    lemma_name_then(a.op.name, x3, b.op.name, y3);
}

/// How many results a line has, and its operation's name: they are the same in both.
proof fn lemma_front_name(m: Module, m2: Module, at: int, x: Seq<char>, y: Seq<char>)
    requires
        known_before(m, m2, at),
        line_text(parts_at(m, at), x) == line_text(parts_at(m2, at), y),
    ensures
        ({
            let (a, b) = (parts_at(m, at), parts_at(m2, at));
            &&& a.many == b.many && a.op.name == b.op.name
            &&& a.reads.text() + (")"@ + from_attributes(a, x)) == b.reads.text() + (")"@
                + from_attributes(b, y))
        }),
{
    assert(writes(m) && writes(m2) && 0 <= at < m.steps@.len() && at < m2.steps@.len()) by {
        reveal(known_before);
    }
    lemma_name_there(m, at);
    lemma_name_there(m2, at);
    lemma_line_then(parts_at(m, at), x, parts_at(m2, at), y);
}

/// A name up to its quotation mark.
proof fn lemma_name_then(a: Seq<char>, x: Seq<char>, b: Seq<char>, y: Seq<char>)
    requires
        made_of(a, |c: char| c != '"') && made_of(b, |c: char| c != '"'),
        a + ("\"("@ + x) == b + ("\"("@ + y),
    ensures
        a == b,
        x == y,
{
    assert("\"("@.len() > 0 && "\"("@[0] == '"') by {
        reveal_strlit("\"(");
    }
    lemma_first("\"("@, x);
    lemma_first("\"("@, y);
    lemma_until(a, "\"("@ + x, b, "\"("@ + y, |c: char| c != '"');
    lemma_behind("\"("@, x, y);
}

/// What is read, up to the parenthesis.
proof fn lemma_reads_then(a: TextList, x: Seq<char>, b: TextList, y: Seq<char>)
    requires
        all_words(a) && all_words(b),
        a.text() + (")"@ + x) == b.text() + (")"@ + y),
    ensures
        one_list(a, b),
        x == y,
{
    assert(")"@.len() > 0 && ")"@[0] == ')') by {
        reveal_strlit(")");
    }
    lemma_first(")"@, x);
    lemma_first(")"@, y);
    lemma_listed_is(a);
    lemma_listed_is(b);
    lemma_until(
        a.text(),
        ")"@ + x,
        b.text(),
        ")"@ + y,
        |c: char| in_word(c) || c == ',' || c == ' ',
    );
    lemma_behind(")"@, x, y);
    lemma_words_are_items(a);
    lemma_words_are_items(b);
    lemma_listed(a, b);
}

/// The same names read, the same values.
proof fn lemma_same_operands(m: Module, m2: Module, at: int)
    requires
        known_before(m, m2, at),
        m.steps@[at].op is Reduce <==> m2.steps@[at].op is Reduce,
        one_list(parts_at(m, at).reads, parts_at(m2, at).reads),
    ensures
        m.steps@[at].operands@ == m2.steps@[at].operands@,
{
    reveal(known_before);
    let (a, b) = (parts_at(m, at).reads, parts_at(m2, at).reads);
    let (s, t) = (m.steps@[at], m2.steps@[at]);
    let (k, front) = (m.inputs@.len(), m.steps@.take(at));
    lemma_step_writes(m, at);
    lemma_step_writes(m2, at);
    let (g, h) = (name_list(k, front, s.operands@), name_list(k, front, t.operands@));
    assert(one_list(g, h)) by {
        reveal(one_list);
        assert forall|j: int| 0 <= j < g.many implies #[trigger] (g.get)(j) == (h.get)(j) by {
            assert((a.get)(j) == (b.get)(j));
        }
    }
    lemma_picked(k, front, s.operands@, t.operands@);
}

/// **What a line reads, and its operation's name**: they are the same in both.
proof fn lemma_front(m: Module, m2: Module, at: int, x: Seq<char>, y: Seq<char>)
    requires
        known_before(m, m2, at),
        m.steps@[at].op is Reduce <==> m2.steps@[at].op is Reduce,
        line_text(parts_at(m, at), x) == line_text(parts_at(m2, at), y),
    ensures
        ({
            let (a, b) = (parts_at(m, at), parts_at(m2, at));
            &&& m.steps@[at].operands@ == m2.steps@[at].operands@
            &&& a.many == b.many && a.op.name == b.op.name
            &&& attributes_text(a.op.attributes) + (region_text(a.op.region) + tail_text(a, x))
                == attributes_text(b.op.attributes) + (region_text(b.op.region) + tail_text(b, y))
        }),
{
    let (a, b) = (parts_at(m, at), parts_at(m2, at));
    assert(writes(m) && writes(m2) && 0 <= at < m.steps@.len() && at < m2.steps@.len()) by {
        reveal(known_before);
    }
    lemma_front_name(m, m2, at, x, y);
    lemma_reads_words(m, at);
    lemma_reads_words(m2, at);
    lemma_reads_then(a.reads, from_attributes(a, x), b.reads, from_attributes(b, y));
    lemma_same_operands(m, m2, at);
}

/// Behind what a line reads and its attributes stands a space, and then a parenthesis or a colon.
proof fn lemma_behind_attributes(m: Module, at: int, x: Seq<char>)
    ensures
        ({
            let z = parts_at(m, at);
            let u = region_text(z.op.region) + tail_text(z, x);
            u.len() >= 2 && (u[1] == '(' || u[1] == ':')
        }),
{
    let z = parts_at(m, at);
    let s = m.steps@[at];
    let t = tail_text(z, x);
    lemma_line_signs();
    lemma_region_first(m, s.op, picked(types_at(m, at), s.operands@), z.to[0]);
    let r = z.op.region;
    if r.len() == 0 {
        lemma_nothing_first(t);
        let rest = z.takes.text() + (") -> "@ + (results_text(z.to) + ("\n"@ + x)));
        assert(t == " : ("@ + rest);
        assert(t[1] == " : ("@[1]);
    } else {
        let u = " "@ + r + t;
        assert(u[1] == r[0]);
    }
}

/// Attributes up to their last sign, in both lines or in neither.
proof fn lemma_attributes_then(k: Seq<char>, u: Seq<char>, l: Seq<char>, v: Seq<char>)
    requires
        attributes_text(k) + u == attributes_text(l) + v,
        u.len() >= 2 && (u[1] == '(' || u[1] == ':'),
        v.len() >= 2 && (v[1] == '(' || v[1] == ':'),
    ensures
        k.len() == 0 <==> l.len() == 0,
        k.len() == 0 ==> u == v,
        k.len() > 0 ==> k + ("}>"@ + u) == l + ("}>"@ + v),
{
    lemma_line_signs();
    let (b, e) = (" <{"@, "}>"@);
    if k.len() == 0 {
        lemma_nothing_first(u);
    } else {
        lemma_right_4(b, k, e, u);
        assert((b + (k + (e + u)))[1] == b[1]);
    }
    if l.len() == 0 {
        lemma_nothing_first(v);
    } else {
        lemma_right_4(b, l, e, v);
        assert((b + (l + (e + v)))[1] == b[1]);
    }
    if k.len() > 0 && l.len() > 0 {
        lemma_behind(b, k + (e + u), l + (e + v));
    }
}

/// Two operations of one name whose attributes stand before `u` and `v` in one text are one, and
/// so are `u` and `v`.
proof fn lemma_operation_then(
    (m, m2): (Module, Module),
    (a, b): (Operation, Operation),
    xs: Seq<Ty>,
    (to, to2): (Ty, Ty),
    (u, v): (Seq<char>, Seq<char>),
)
    requires
        m.chips == m2.chips && writes(m) && writes(m2) && one_kernel_a_name(m, m2),
        op_writes(m, a, to) && op_writes(m2, b, to2),
        operation_text(m, a, xs, to).name == operation_text(m2, b, xs, to2).name,
        attributes_text(operation_text(m, a, xs, to).attributes) + u == attributes_text(
            operation_text(m2, b, xs, to2).attributes,
        ) + v,
        u.len() >= 2 && (u[1] == '(' || u[1] == ':'),
        v.len() >= 2 && (v[1] == '(' || v[1] == ':'),
    ensures
        same_operation(m, a, m2, b, to),
        u == v,
{
    let (k, l) = (
        operation_text(m, a, xs, to).attributes,
        operation_text(m2, b, xs, to2).attributes,
    );
    lemma_attributes_then(k, u, l, v);
    lemma_line_signs();
    let (ms, ops, tos) = ((m, m2), (a, b), (to, to2));
    if k.len() == 0 {
        assert(k =~= l);
        lemma_operation(ms, ops, xs, tos, (seq!['}'], seq!['}']));
    } else {
        lemma_first("}>"@, u);
        lemma_first("}>"@, v);
        lemma_operation(ms, ops, xs, tos, ("}>"@ + u, "}>"@ + v));
        lemma_behind("}>"@, u, v);
    }
}

/// **Its operation**, once its name and what it reads are known.
proof fn lemma_back(m: Module, m2: Module, at: int, x: Seq<char>, y: Seq<char>)
    requires
        known_before(m, m2, at),
        m.steps@[at].operands@ == m2.steps@[at].operands@,
        ({
            let (a, b) = (parts_at(m, at), parts_at(m2, at));
            &&& a.many == b.many && a.op.name == b.op.name
            &&& attributes_text(a.op.attributes) + (region_text(a.op.region) + tail_text(a, x))
                == attributes_text(b.op.attributes) + (region_text(b.op.region) + tail_text(b, y))
        }),
    ensures
        same_operation(m, m.steps@[at].op, m2, m2.steps@[at].op, parts_at(m, at).to[0]),
        region_text(parts_at(m, at).op.region) + tail_text(parts_at(m, at), x) == region_text(
            parts_at(m2, at).op.region,
        ) + tail_text(parts_at(m2, at), y),
{
    let (a, b) = (parts_at(m, at), parts_at(m2, at));
    let (s, t) = (m.steps@[at], m2.steps@[at]);
    let (u, v) = (
        region_text(a.op.region) + tail_text(a, x),
        region_text(b.op.region) + tail_text(b, y),
    );
    assert(writes(m) && writes(m2) && m.chips == m2.chips && one_kernel_a_name(m, m2) && types_at(
        m,
        at,
    ) == types_at(m2, at) && 0 <= at < m.steps@.len() && at < m2.steps@.len()) by {
        reveal(known_before);
    }
    let xs = picked(types_at(m, at), s.operands@);
    lemma_step_writes(m, at);
    lemma_step_writes(m2, at);
    lemma_behind_attributes(m, at, x);
    lemma_behind_attributes(m2, at, y);
    lemma_operation_then((m, m2), (s.op, t.op), xs, (a.to[0], b.to[0]), (u, v));
}

/// Two operations of one kind have one region, a reduction by the word of its fold.
proof fn lemma_region_by_kind(
    (m, m2): (Module, Module),
    (a, b): (Operation, Operation),
    xs: Seq<Ty>,
    (to, to2): (Ty, Ty),
)
    requires
        kind(a) == kind(b),
        !is_abbreviation(a),
    ensures
        a is Reduce <==> b is Reduce,
        !(a is Reduce) ==> operation_text(m, a, xs, to).region == operation_text(
            m2,
            b,
            xs,
            to2,
        ).region,
        a is Reduce ==> operation_text(m, a, xs, to).region == folding(
            fold_text(a->fold),
            xs[0].element,
        ) && operation_text(m2, b, xs, to2).region == folding(fold_text(b->fold), xs[0].element),
{
    reveal(kind);
    if a is Reduce || a is AllReduce {
        lemma_fold_region(m, a, xs, to);
        lemma_fold_region(m2, b, xs, to2);
    } else if puts(a) {
        lemma_put_region(m, a, xs, to);
        lemma_put_region(m2, b, xs, to2);
    } else if a is SortDescending {
        lemma_sort_region(m, xs, to);
        lemma_sort_region(m2, xs, to2);
    } else {
        lemma_no_region(m, a, xs, to);
        lemma_no_region(m2, b, xs, to2);
    }
}

/// The region of a reduction, and of any other operation: that of the same one.
proof fn lemma_same_region(
    (m, m2): (Module, Module),
    (a, b): (Operation, Operation),
    xs: Seq<Ty>,
    (to, to2): (Ty, Ty),
)
    requires
        same_operation(m, a, m2, b, to),
        !is_abbreviation(a),
    ensures
        a is Reduce <==> b is Reduce,
        !(a is Reduce) ==> operation_text(m, a, xs, to).region == operation_text(
            m2,
            b,
            xs,
            to2,
        ).region,
        a is Reduce ==> operation_text(m, a, xs, to).region == folding(
            fold_text(a->fold),
            xs[0].element,
        ) && operation_text(m2, b, xs, to2).region == folding(fold_text(b->fold), xs[0].element),
{
    reveal(same_operation);
    reveal(kind);
    lemma_same_kind(m, a, m2, b, to);
    lemma_region_by_kind((m, m2), (a, b), xs, (to, to2));
}

/// The end of a line, behind its region.
proof fn lemma_tail(a: StepLineParts, x: Seq<char>, b: StepLineParts, y: Seq<char>)
    requires
        a.takes == b.takes && a.to.len() == b.to.len(),
        tail_text(a, x) == tail_text(b, y),
    ensures
        a.to == b.to,
        x == y,
{
    let (x3, y3) = (results_text(a.to) + ("\n"@ + x), results_text(b.to) + ("\n"@ + y));
    lemma_behind(" : ("@, a.takes.text() + (") -> "@ + x3), b.takes.text() + (") -> "@ + y3));
    lemma_behind(a.takes.text(), ") -> "@ + x3, ") -> "@ + y3);
    lemma_behind(") -> "@, x3, y3);
    lemma_results(a.to, x, b.to, y);
}

/// **The types that it gives**, once the operation is known, and which fold it is.
proof fn lemma_end(m: Module, m2: Module, at: int, x: Seq<char>, y: Seq<char>)
    requires
        known_before(m, m2, at),
        m.steps@[at].operands@ == m2.steps@[at].operands@,
        parts_at(m, at).many == parts_at(m2, at).many,
        same_operation(m, m.steps@[at].op, m2, m2.steps@[at].op, parts_at(m, at).to[0]),
        !is_abbreviation(m.steps@[at].op),
        region_text(parts_at(m, at).op.region) + tail_text(parts_at(m, at), x) == region_text(
            parts_at(m2, at).op.region,
        ) + tail_text(parts_at(m2, at), y),
    ensures
        same_step(m, m2, at),
        x == y,
{
    assert(types_at(m, at) == types_at(m2, at)) by {
        reveal(known_before);
    }
    let (a, b) = (parts_at(m, at), parts_at(m2, at));
    let (s, t) = (m.steps@[at], m2.steps@[at]);
    let (u, v) = (tail_text(a, x), tail_text(b, y));
    let xs = picked(types_at(m, at), s.operands@);
    lemma_same_region((m, m2), (s.op, t.op), xs, (a.to[0], b.to[0]));
    assert(a.takes == b.takes);
    if s.op is Reduce {
        let e = xs[0].element;
        let (f, g) = (s.op->fold, t.op->fold);
        let (r, q) = (a.op.region, b.op.region);
        lemma_folding_first(fold_text(f), e);
        lemma_folding_first(fold_text(g), e);
        lemma_joined(" "@, r, u);
        lemma_joined(" "@, q, v);
        lemma_behind(" "@, r + u, q + v);
        lemma_folding(f, g, e, u, v);
    } else {
        lemma_behind(region_text(a.op.region), u, v);
    }
    lemma_tail(a, x, b, y);
}

/// A reduction's first line, and what follows it.
proof fn lemma_start(f: Fold, e: Element, x: Seq<char>, g: Fold, h: Element, y: Seq<char>)
    requires
        start_text(f, e, x) == start_text(g, h, y),
    ensures
        x == y,
{
    reveal(neutral_text);
    let l = " = \"stablehlo.constant\"() <{value = dense<"@;
    let none = Seq::<u64>::empty();
    let (t, u) = (Ty { element: e, shape: none }, Ty { element: h, shape: none });
    reveal_strlit("");
    assert(one_text(e) =~= type_text(t));
    assert(one_text(h) =~= type_text(u));
    let (x2, y2) = (one_text(e) + ("\n"@ + x), one_text(h) + ("\n"@ + y));
    let (x1, y1) = (one_text(e) + ("}> : () -> "@ + x2), one_text(h) + ("}> : () -> "@ + y2));
    let (n, k) = (neutral_text(f, e), neutral_text(g, h));
    reveal_strlit("> : ");
    lemma_behind(l, n + ("> : "@ + x1), k + ("> : "@ + y1));
    lemma_neutral_is(f, e);
    lemma_neutral_is(g, h);
    assert(("> : "@ + x1)[0] == '>' && ("> : "@ + y1)[0] == '>');
    lemma_until(n, "> : "@ + x1, k, "> : "@ + y1, |c: char| c != '>');
    lemma_behind("> : "@, x1, y1);
    lemma_type(t, "}> : () -> "@ + x2, u, "}> : () -> "@ + y2);
    lemma_behind("}> : () -> "@, x2, y2);
    lemma_type(t, "\n"@ + x, u, "\n"@ + y);
    lemma_behind("\n"@, x, y);
}

/// Which of the two beginnings a step's text has.
proof fn lemma_step_begins(m: Module, at: int, x: Seq<char>)
    ensures
        ({
            let s = step_text(m, at) + x;
            &&& s.len() > 3 && s[2] == '%'
            &&& s[3] == if m.steps@[at].op is Reduce {
                'i'
            } else {
                'v'
            }
        }),
{
    lemma_line(m, at, x);
    reveal_strlit("  %v");
    reveal_strlit("  %i");
    let n = decimal(at as nat);
    let line = "  %v"@ + (n + line_text(parts_at(m, at), x));
    let op = m.steps@[at].op;
    let e = picked(types_at(m, at), m.steps@[at].operands@)[0].element;
    let rest = n + start_text(op->fold, e, line);
    assert(("  %i"@ + rest)[2] == "  %i"@[2] && ("  %i"@ + rest)[3] == "  %i"@[3]);
    assert(line[2] == "  %v"@[2] && line[3] == "  %v"@[3]);
}

/// Two steps' lines without a reduction's first one.
proof fn lemma_own_lines(m: Module, m2: Module, at: int, x: Seq<char>, y: Seq<char>)
    requires
        step_text(m, at) + x == step_text(m2, at) + y,
    ensures
        m.steps@[at].op is Reduce <==> m2.steps@[at].op is Reduce,
        line_text(parts_at(m, at), x) == line_text(parts_at(m2, at), y),
{
    let (s, t) = (m.steps@[at], m2.steps@[at]);
    let n = decimal(at as nat);
    let (u, v) = (line_text(parts_at(m, at), x), line_text(parts_at(m2, at), y));
    let (l, k) = ("  %v"@ + (n + u), "  %v"@ + (n + v));
    lemma_step_begins(m, at, x);
    lemma_step_begins(m2, at, y);
    lemma_line(m, at, x);
    lemma_line(m2, at, y);
    if s.op is Reduce {
        let e = picked(types_at(m, at), s.operands@)[0].element;
        let h = picked(types_at(m2, at), t.operands@)[0].element;
        let (a, b) = (start_text(s.op->fold, e, l), start_text(t.op->fold, h, k));
        lemma_behind("  %i"@, n + a, n + b);
        lemma_behind(n, a, b);
        lemma_start(s.op->fold, e, l, t.op->fold, h, k);
    }
    lemma_behind("  %v"@, n + u, n + v);
    lemma_behind(n, u, v);
}

/// **Two steps with one text are one step**, if the values before them are the same, and what
/// follows is the same too.
pub proof fn lemma_step(m: Module, m2: Module, at: int, x: Seq<char>, y: Seq<char>)
    requires
        known_before(m, m2, at),
        step_text(m, at) + x == step_text(m2, at) + y,
    ensures
        same_step(m, m2, at),
        x == y,
{
    assert(!is_abbreviation(m.steps@[at].op)) by {
        reveal(known_before);
        lemma_step_writes(m, at);
    }
    lemma_own_lines(m, m2, at, x, y);
    lemma_front(m, m2, at, x, y);
    lemma_back(m, m2, at, x, y);
    lemma_end(m, m2, at, x, y);
}

/// A step's text begins with two spaces and a `%`.
pub(crate) proof fn lemma_step_first(m: Module, at: int, x: Seq<char>)
    ensures
        (step_text(m, at) + x).len() > 2 && (step_text(m, at) + x)[2] == '%',
{
    lemma_step_begins(m, at, x);
}

/// The lines of the steps behind step `at`, and `x` after them.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn steps_from(m: Module, at: int, x: Seq<char>) -> Seq<char>
    decreases m.steps@.len() - at,
{
    if at >= m.steps@.len() {
        x
    } else {
        step_text(m, at) + steps_from(m, at + 1, x)
    }
}

/// All steps' lines, cut behind the first `at`.
pub proof fn lemma_steps_from(m: Module, at: int, x: Seq<char>)
    requires
        0 <= at <= m.steps@.len(),
    ensures
        steps_text(m, m.steps@.len() as int) + x == steps_text(m, at) + steps_from(m, at, x),
    decreases m.steps@.len() - at,
{
    if at < m.steps@.len() {
        lemma_steps_from(m, at + 1, x);
        lemma_joined(steps_text(m, at), step_text(m, at), steps_from(m, at + 1, x));
    }
}

} // verus!
