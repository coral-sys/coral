//! **How a chat template reads a message's content**, detected from the template as vLLM detects it
//! (`vllm/renderers/hf.py`, `_detect_content_format`): a template that loops over a message's
//! `content` takes the list of content parts (`openai`); any other takes the parts' texts joined
//! with a newline (`string`).
//!
//! As in vLLM, the detection first finds the names `messages` is bound to (directly, through `set`,
//! or through a `namespace`) and the loop variables that iterate over those names. The template
//! takes the list of parts if it has one of these loops:
//! - a loop over the `content` of one of those variables;
//! - a loop inside a macro over a macro parameter that some call fills with a message's `content`
//!   (the innermost enclosing macro that has such a parameter counts, as in vLLM a later macro
//!   overwrites an earlier one's);
//! - a loop outside any macro over a variable named `content`.
//!
//! Only `set` binds an alias (not `with`), and a matching loop whose target is not a single name
//! makes the template read content as a string: vLLM's assertion fails there and it falls back to
//! `string`. A template that minijinja cannot parse is refused when it loads
//! ([`super::ChatTemplate::new`]); vLLM would fall back to `string`, but this server could not
//! render it anyway.
use std::collections::BTreeSet;

use minijinja::machinery::ast::{CallArg, Expr, Stmt};

/// What a template takes as a message's content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentFormat {
    /// The texts of the message's parts, joined with `"\n"`.
    String,
    /// The parts themselves: a text is `{"type": "text", "text": ...}` and an image `{"type":
    /// "image"}`.
    OpenAi,
}

/// Everything the detection reads from a template: its assignments, its loops (with the macro each
/// is in, if any), its macros and its calls.
#[derive(Default)]
struct Nodes<'t, 'a> {
    sets: Vec<(&'t Expr<'a>, &'t Expr<'a>)>,
    loops: Vec<(&'t Expr<'a>, &'t Expr<'a>, Option<usize>)>,
    macros: Vec<(&'t str, &'t [Expr<'a>], Option<usize>)>,
    calls: Vec<(&'t Expr<'a>, &'t [CallArg<'a>])>,
}

impl<'t, 'a> Nodes<'t, 'a> {
    fn stmts(&mut self, body: &'t [Stmt<'a>], in_macro: Option<usize>) {
        for s in body {
            self.stmt(s, in_macro);
        }
    }

    fn stmt(&mut self, s: &'t Stmt<'a>, in_macro: Option<usize>) {
        match s {
            Stmt::Template(t) => self.stmts(&t.children, in_macro),
            Stmt::EmitExpr(e) => self.expr(&e.expr),
            Stmt::ForLoop(f) => {
                self.loops.push((&f.target, &f.iter, in_macro));
                self.expr(&f.iter);
                if let Some(e) = &f.filter_expr {
                    self.expr(e);
                }
                self.stmts(&f.body, in_macro);
                self.stmts(&f.else_body, in_macro);
            }
            Stmt::IfCond(c) => {
                self.expr(&c.expr);
                self.stmts(&c.true_body, in_macro);
                self.stmts(&c.false_body, in_macro);
            }
            Stmt::WithBlock(w) => {
                // vLLM follows only `set` (jinja2 Assign) for aliases, not `with`.
                for (_, value) in &w.assignments {
                    self.expr(value);
                }
                self.stmts(&w.body, in_macro);
            }
            Stmt::Set(set) => {
                self.sets.push((&set.target, &set.expr));
                self.expr(&set.expr);
            }
            Stmt::SetBlock(b) => self.stmts(&b.body, in_macro),
            Stmt::AutoEscape(b) => self.stmts(&b.body, in_macro),
            Stmt::FilterBlock(b) => self.stmts(&b.body, in_macro),
            Stmt::Macro(m) => {
                self.macros.push((m.name, &m.args, in_macro));
                let at = self.macros.len() - 1;
                self.stmts(&m.body, Some(at));
            }
            Stmt::CallBlock(c) => {
                self.calls.push((&c.call.expr, &c.call.args));
                c.call.args.iter().for_each(|a| self.arg(a));
                self.stmts(&c.macro_decl.body, in_macro);
            }
            Stmt::Do(d) => {
                self.calls.push((&d.call.expr, &d.call.args));
                d.call.args.iter().for_each(|a| self.arg(a));
            }
            Stmt::EmitRaw(_) | Stmt::Continue(_) | Stmt::Break(_) => {}
        }
    }

    fn arg(&mut self, a: &'t CallArg<'a>) {
        match a {
            CallArg::Pos(e)
            | CallArg::Kwarg(_, e)
            | CallArg::PosSplat(e)
            | CallArg::KwargSplat(e) => self.expr(e),
        }
    }

    fn expr(&mut self, e: &'t Expr<'a>) {
        match e {
            Expr::Var(_) | Expr::Const(_) => {}
            Expr::Slice(s) => {
                self.expr(&s.expr);
                for x in [&s.start, &s.stop, &s.step].into_iter().flatten() {
                    self.expr(x);
                }
            }
            Expr::UnaryOp(u) => self.expr(&u.expr),
            Expr::BinOp(b) => {
                self.expr(&b.left);
                self.expr(&b.right);
            }
            Expr::Compare(c) => {
                self.expr(&c.expr);
                for op in &c.ops {
                    self.expr(&op.expr);
                }
            }
            Expr::IfExpr(i) => {
                self.expr(&i.test_expr);
                self.expr(&i.true_expr);
                if let Some(x) = &i.false_expr {
                    self.expr(x);
                }
            }
            Expr::Filter(f) => {
                if let Some(x) = &f.expr {
                    self.expr(x);
                }
                f.args.iter().for_each(|a| self.arg(a));
            }
            Expr::Test(t) => {
                self.expr(&t.expr);
                t.args.iter().for_each(|a| self.arg(a));
            }
            Expr::GetAttr(g) => self.expr(&g.expr),
            Expr::GetItem(g) => {
                self.expr(&g.expr);
                self.expr(&g.subscript_expr);
            }
            Expr::Call(c) => {
                self.calls.push((&c.expr, &c.args));
                self.expr(&c.expr);
                c.args.iter().for_each(|a| self.arg(a));
            }
            Expr::List(l) => l.items.iter().for_each(|x| self.expr(x)),
            Expr::Tuple(t) => t.items.iter().for_each(|x| self.expr(x)),
            Expr::Map(m) => {
                m.keys.iter().for_each(|x| self.expr(x));
                m.values.iter().for_each(|x| self.expr(x));
            }
        }
    }
}

/// The name a variable expression loads, if it is one.
fn var_name<'t>(e: &'t Expr<'_>) -> Option<&'t str> {
    match e {
        Expr::Var(v) => Some(v.id),
        _ => None,
    }
}

/// The dotted name an attribute target such as `ns.rest` writes, if it is one.
fn dotted(e: &Expr<'_>) -> Option<String> {
    match e {
        Expr::Var(v) => Some(v.id.to_owned()),
        Expr::GetAttr(g) => dotted(&g.expr).map(|base| format!("{base}.{}", g.name)),
        _ => None,
    }
}

/// `e` loads variable `name` (a dotted name like `ns.rest` matches the attribute access).
fn is_var(e: &Expr<'_>, name: &str) -> bool {
    match e {
        Expr::Var(v) => v.id == name,
        Expr::GetAttr(g) => match name.rsplit_once('.') {
            Some((base, attr)) => g.name == attr && is_var(&g.expr, base),
            None => false,
        },
        _ => false,
    }
}

/// `e` reads key `key` of variable `name`: `name[key]` or `name.key`.
fn is_attr(e: &Expr<'_>, name: &str, key: &str) -> bool {
    match e {
        Expr::GetItem(g) => {
            is_var(&g.expr, name)
                && matches!(&g.subscript_expr, Expr::Const(c) if c.value.as_str() == Some(key))
        }
        Expr::GetAttr(g) => g.name == key && is_var(&g.expr, name),
        _ => false,
    }
}

/// `e` is variable `name` (or its key `key`), possibly through a filter, a test or a slice.
fn is_var_or_elems(e: &Expr<'_>, name: &str, key: Option<&str>) -> bool {
    match e {
        Expr::Filter(f) => f
            .expr
            .as_ref()
            .is_some_and(|x| is_var_or_elems(x, name, key)),
        Expr::Test(t) => is_var_or_elems(&t.expr, name, key),
        Expr::GetItem(g) if matches!(g.subscript_expr, Expr::Slice(_)) => {
            is_var_or_elems(&g.expr, name, key)
        }
        Expr::Slice(s) => is_var_or_elems(&s.expr, name, key),
        _ => match key {
            Some(k) => is_attr(e, name, k),
            None => is_var(e, name),
        },
    }
}

/// Every name `messages` is bound to: itself, then each `set` of it (or of an alias), each
/// `namespace(..=it)` field and each `set ns.x = it`, breadth first.
fn aliases_of_messages(n: &Nodes<'_, '_>) -> Vec<String> {
    let mut names = vec!["messages".to_owned()];
    let mut seen: BTreeSet<String> = names.iter().cloned().collect();
    let mut at = 0;
    while at < names.len() {
        let related = names[at].clone();
        at += 1;
        for (lhs, rhs) in &n.sets {
            let mut found = Vec::new();
            if let Some(l) = var_name(lhs) {
                if is_var_or_elems(rhs, &related, None) {
                    found.push(l.to_owned());
                }
                if let Expr::Call(c) = rhs {
                    if var_name(&c.expr) == Some("namespace") {
                        for a in &c.args {
                            if let CallArg::Kwarg(k, v) = a {
                                if is_var_or_elems(v, &related, None) {
                                    found.push(format!("{l}.{k}"));
                                }
                            }
                        }
                    }
                }
            } else if matches!(lhs, Expr::GetAttr(_)) && is_var_or_elems(rhs, &related, None) {
                found.extend(dotted(lhs));
            }
            for f in found {
                if seen.insert(f.clone()) {
                    names.push(f);
                }
            }
        }
    }
    names
}

/// **The content format of template `source`** (after the `{% generation %}` rewrite), or `None`
/// when it does not parse.
pub fn detect(source: &str) -> Option<ContentFormat> {
    let syntax = minijinja::syntax::SyntaxConfig::default();
    let ast = minijinja::machinery::parse(source, "chat", syntax).ok()?;
    let mut n = Nodes::default();
    n.stmt(&ast, None);
    let messages = aliases_of_messages(&n);
    let mut message_vars: Vec<&str> = Vec::new();
    for (target, iter, _) in &n.loops {
        if messages.iter().any(|m| is_var_or_elems(iter, m, None)) {
            match var_name(target) {
                Some(t) => message_vars.push(t),
                None => return Some(ContentFormat::String),
            }
        }
    }
    // For each macro, its parameters that some call fills with a message's content.
    let content_params: Vec<BTreeSet<&str>> = n
        .macros
        .iter()
        .map(|(name, params, _)| {
            let mut got = BTreeSet::new();
            for (callee, args) in &n.calls {
                if var_name(callee) != Some(*name) {
                    continue;
                }
                let mut pos = 0;
                for a in args.iter() {
                    match a {
                        CallArg::Pos(e) => {
                            if let Some(p) = params.get(pos).and_then(var_name) {
                                if message_vars
                                    .iter()
                                    .any(|m| is_var_or_elems(e, m, Some("content")))
                                {
                                    got.insert(p);
                                }
                            }
                            pos += 1;
                        }
                        CallArg::Kwarg(k, e) => {
                            if params.iter().any(|p| var_name(p) == Some(*k))
                                && message_vars
                                    .iter()
                                    .any(|m| is_var_or_elems(e, m, Some("content")))
                            {
                                got.insert(*k);
                            }
                        }
                        CallArg::PosSplat(_) | CallArg::KwargSplat(_) => {}
                    }
                }
            }
            got
        })
        .collect();
    // The parameters a loop in macro `m` may read content through: those of the innermost enclosing
    // macro that has any.
    let params_of = |mut m: Option<usize>| -> Option<&BTreeSet<&str>> {
        while let Some(i) = m {
            match content_params.get(i) {
                Some(ps) if !ps.is_empty() => return Some(ps),
                _ => m = n.macros.get(i).and_then(|x| x.2),
            }
        }
        None
    };
    for (target, iter, in_macro) in &n.loops {
        let reads_content = message_vars
            .iter()
            .any(|m| is_var_or_elems(iter, m, Some("content")))
            || match (var_name(iter), in_macro) {
                (Some(name), Some(_)) => params_of(*in_macro).is_some_and(|ps| ps.contains(name)),
                (Some(name), None) => name == "content",
                (None, _) => false,
            };
        if reads_content {
            return Some(if var_name(target).is_some() {
                ContentFormat::OpenAi
            } else {
                ContentFormat::String
            });
        }
    }
    Some(ContentFormat::String)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loops_over_message_content_take_parts() {
        let open = Some(ContentFormat::OpenAi);
        let string = Some(ContentFormat::String);
        assert_eq!(
            detect("{% for m in messages %}{{ m.content }}{% endfor %}"),
            string
        );
        assert_eq!(
            detect("{% for m in messages %}{% for p in m['content'] %}{{ p.text }}{% endfor %}{% endfor %}"),
            open
        );
        assert_eq!(
            detect("{% for m in messages[1:] %}{% for p in m.content %}{% endfor %}{% endfor %}"),
            open
        );
        let alias = "{% set ns = namespace(rest=messages) %}{% for m in ns.rest %}{% for p in m.content %}{% endfor %}{% endfor %}";
        assert_eq!(detect(alias), open);
        let via_set = "{% set loop_messages = messages %}{% for m in loop_messages %}{% for p in m.content %}{% endfor %}{% endfor %}";
        assert_eq!(detect(via_set), open);
        let in_macro = "{% macro r(c) %}{% for p in c %}{{ p.text }}{% endfor %}{% endmacro %}{% for m in messages %}{{ r(m.content) }}{% endfor %}";
        assert_eq!(detect(in_macro), open);
        let other_macro = "{% macro r(c) %}{% for p in c %}{% endfor %}{% endmacro %}{% for m in messages %}{{ r(m.role) }}{% endfor %}";
        assert_eq!(detect(other_macro), string);
        assert_eq!(detect("{% for p in content %}{% endfor %}"), open);
        assert_eq!(
            detect("{% for x in other %}{% for p in x.content %}{% endfor %}{% endfor %}"),
            string
        );
        assert_eq!(detect("{% for"), None);
        // `with` binds no alias, as in vLLM; `set` does.
        let with =
            "{% with ms = messages %}{% for m in ms %}{% for p in m.content %}{% endfor %}{% endfor %}{% endwith %}";
        assert_eq!(detect(with), string);
        // A matching loop with a tuple target reads content as a string, as vLLM's
        // assert-then-default does.
        assert_eq!(
            detect("{% for a, b in messages %}{% for p in a.content %}{% endfor %}{% endfor %}"),
            string
        );
        assert_eq!(
            detect("{% for m in messages %}{% for k, v in m.content %}{% endfor %}{% endfor %}"),
            string
        );
        // A loop in an inner macro without content parameters reads through the outer macro's.
        let nested =
            "{% macro o(c) %}{% macro i(x) %}{% for p in c %}{% endfor %}{% endmacro %}{{ i(1) }}{% endmacro %}\
                      {% for m in messages %}{{ o(m.content) }}{% endfor %}";
        assert_eq!(detect(nested), open);
    }
}
