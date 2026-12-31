//! Applies a table of forms to tokens. A form is a kind, a pattern and what it becomes, all three
//! as text.
//!
//! In a pattern `$kind` reads one of that kind, `$kind*` any number with commas between them,
//! `$kind+` any number side by side; every other token stands for itself. The forms of a kind are
//! tried in their order, and the first that reads is taken. `name`, `small` (a name in small
//! letters), `literal` and `comma` (one that may be missing) are kinds of this file. In what a form
//! becomes, `$1` is the first `$` of its pattern, rewritten; `$text(1)` its tokens as a text,
//! `"name"`, and `$same(1)` its tokens as they are. A form may become several things: behind
//! `@word` stands another, which `$word(1)` in the form around it asks for; a form without it
//! becomes nothing there. `$0` is what stands before this form in the form around it, which it
//! takes in: so `- b` makes `sub(a, b)`.
use proc_macro::{Delimiter, Group, Literal, Spacing, Span, TokenStream, TokenTree};
use std::cell::RefCell;

/// Tokens of one level, and the place behind them.
#[derive(Clone)]
struct Text(Vec<TokenTree>, Span);

/// A row of the table: a kind, a pattern, and each thing that it becomes by its word; the first has
/// none.
struct Form<'a>(&'a str, Text, Vec<(String, Text)>);

/// What a `$` of a pattern read: its kind, `*` or `+` if one stood there, and the tokens.
type Part = (String, Option<char>, Text);

struct Table<'a> {
    root: TokenStream,
    forms: Vec<Form<'a>>,
    /// The farthest place where a reading ended, and what could have stood there.
    far: RefCell<(Span, Vec<String>)>,
}

/// The `kind_root` prefix of the attribute supplies `$root` in every output form.
/// Read the remaining `{ attr } item` as one form of `kind`.
pub fn rewrite(
    forms: &[(&str, &str, &str)],
    kind: &str,
    attr: TokenStream,
    item: TokenStream,
) -> TokenStream {
    let here = Span::call_site();
    let far = RefCell::new((here, vec![]));
    let forms = forms
        .iter()
        .map(|(kind, from, to)| Form::parsed(kind, from, to));
    let mut table = Table {
        root: TokenStream::new(),
        forms: forms.collect::<Option<_>>().unwrap_or_default(),
        far,
    };
    if let Some(out) = table.expand(kind, Text(attr.into_iter().collect(), here), item) {
        return out;
    }
    let (place, wants) = &*table.far.borrow();
    let why = format!(
        "no form of a contract reads this; here could stand: {}",
        wants.join("  ")
    );
    let error = format!("::core::compile_error! {{ {why:?} }}").parse::<TokenStream>();
    error
        .into_iter()
        .flatten()
        .map(|t| placed(t, *place))
        .collect()
}

fn placed(mut t: TokenTree, at: Span) -> TokenTree {
    t.set_span(at);
    t
}

/// Which of `signs` stands at `t`.
fn sign(t: Option<&TokenTree>, signs: &[char]) -> Option<char> {
    match t {
        Some(TokenTree::Punct(p)) if signs.contains(&p.as_char()) => Some(p.as_char()),
        _ => None,
    }
}

impl<'a> Form<'a> {
    /// None where a text of the table is no tokens.
    fn parsed(kind: &'a str, from: &str, to: &str) -> Option<Self> {
        let tokens = |s: &str| {
            Some(Text(
                s.parse::<TokenStream>().ok()?.into_iter().collect(),
                Span::call_site(),
            ))
        };
        let (word, first) = (String::new(), to.split('@').next()?);
        let mut becomes = vec![(word, tokens(first)?)];
        for more in to.split('@').skip(1) {
            let (word, text) = more.split_once(' ')?;
            becomes.push((word.into(), tokens(text)?));
        }
        Some(Form(kind, tokens(from)?, becomes))
    }
}

impl Text {
    fn place(&self, at: usize) -> Span {
        self.0.get(at).map_or(self.1, TokenTree::span)
    }
    fn inside(g: &Group) -> Text {
        Text(g.stream().into_iter().collect(), g.span_close())
    }
}

impl Table<'_> {
    fn expand(&mut self, kind: &str, attr: Text, item: TokenStream) -> Option<TokenStream> {
        let mut at = 0;
        let (prefix, parts) = self.read(&format!("{kind}_root"), &attr, &mut at)?;
        let (_, template) = prefix?.2.first()?;
        self.root = self.fill(template, &parts, attr.place(0), &mut TokenStream::new())?;

        let rest = attr.0.into_iter().skip(at).collect();
        let group = TokenTree::from(Group::new(Delimiter::Brace, rest));
        let text = Text([group].into_iter().chain(item).collect(), attr.1);
        let mut out = TokenStream::new();
        self.write("", &(kind.into(), None, text), &mut out)?;
        Some(out)
    }

    /// No reading goes on at token `at`, where `want` could stand.
    fn stuck(&self, text: &Text, at: usize, want: String) -> bool {
        let (here, mut far) = (text.place(at), self.far.borrow_mut());
        let order = |s: Span| (s.line(), s.column());
        if far.1.is_empty() || order(here) > order(far.0) {
            *far = (here, vec![]);
        }
        if order(here) == order(far.0) && !far.1.contains(&want) {
            far.1.push(want);
        }
        false
    }

    fn ends(&self, text: &Text, at: usize) -> bool {
        at == text.0.len() || self.stuck(text, at, "the end".into())
    }

    /// Reads one of `kind` from token `at` on: the form that read it, none for a kind of this file,
    /// and its parts.
    fn read(
        &self,
        kind: &str,
        text: &Text,
        at: &mut usize,
    ) -> Option<(Option<&Form<'_>>, Vec<Part>)> {
        let good = match (kind, text.0.get(*at)) {
            ("name", Some(TokenTree::Ident(_))) | ("literal", Some(TokenTree::Literal(_))) => true,
            ("small", Some(TokenTree::Ident(i))) => i.to_string().starts_with(char::is_lowercase),
            ("comma", t) if sign(t, &[',']).is_none() => return Some((None, vec![])),
            ("comma", _) => true,
            ("name" | "small" | "literal", _) => self.stuck(text, *at, format!("a {kind}")),
            _ => {
                return self.forms.iter().filter(|f| f.0 == kind).find_map(|form| {
                    let (mut end, mut parts) = (*at, vec![]);
                    let read = self.follows(&form.1, text, &mut end, &mut parts);
                    read.then(|| *at = end)?;
                    Some((Some(form), parts))
                })
            }
        };
        *at += usize::from(good);
        good.then_some((None, vec![]))
    }

    /// Whether `text` goes on from token `at` as `pattern` says.
    fn follows(&self, pattern: &Text, text: &Text, at: &mut usize, parts: &mut Vec<Part>) -> bool {
        let mut wants = pattern.0.iter().peekable();
        while let Some(want) = wants.next() {
            if sign(Some(want), &['$']).is_some() {
                let kind = wants.next().map_or(String::new(), |k| k.to_string());
                let (from, many) = (*at, sign(wants.peek().copied(), &['*', '+']));
                if many.is_none() && self.read(&kind, text, at).is_none() {
                    return false;
                }
                if many.is_some() {
                    wants.next();
                    while self.read(&kind, text, at).is_some() {
                        if many == Some('*') && sign(text.0.get(*at), &[',']).is_none() {
                            break;
                        }
                        *at += usize::from(many == Some('*'));
                    }
                }
                parts.push((
                    kind,
                    many,
                    Text(text.0[from..*at].to_vec(), text.place(*at)),
                ));
                continue;
            }
            let same = match (want, text.0.get(*at)) {
                (TokenTree::Group(w), Some(TokenTree::Group(g)))
                    if w.delimiter() == g.delimiter() =>
                {
                    let (inner, mut end) = (Text::inside(g), 0);
                    if !self.follows(&Text::inside(w), &inner, &mut end, parts)
                        || !self.ends(&inner, end)
                    {
                        return false;
                    }
                    true
                }
                // `= =` is no `==`.
                (TokenTree::Punct(w), Some(TokenTree::Punct(p))) => {
                    w.as_char() == p.as_char()
                        && (w.spacing() == Spacing::Alone || p.spacing() == Spacing::Joint)
                }
                (TokenTree::Ident(w), Some(TokenTree::Ident(i))) => w.to_string() == i.to_string(),
                _ => false,
            };
            if !same {
                let want = match want {
                    TokenTree::Group(g) => {
                        Group::new(g.delimiter(), TokenStream::new()).to_string()
                    }
                    t => t.to_string(),
                };
                return self.stuck(text, *at, format!("`{want}`"));
            }
            *at += 1;
        }
        true
    }

    /// What the tokens of a part become by `word`, behind `out`.
    fn write(&self, word: &str, (kind, many, text): &Part, out: &mut TokenStream) -> Option<()> {
        if word == "same" {
            out.extend(text.0.iter().cloned());
            return Some(());
        }
        if word == "text" {
            let all: String = text
                .0
                .iter()
                .map(|t| t.to_string().trim_start_matches("r#").to_string())
                .collect();
            out.extend([placed(Literal::string(&all).into(), text.place(0))]);
            return Some(());
        }
        let mut at = 0;
        while at < text.0.len() || many.is_none() {
            let from = at;
            match self.read(kind, text, &mut at)? {
                (Some(form), parts) => {
                    if let Some((_, to)) = form.2.iter().find(|(w, _)| w == word) {
                        let one = self.fill(to, &parts, text.place(from), out)?;
                        out.extend(one);
                    }
                }
                (None, _) => out.extend(text.0.get(from).filter(|_| kind != "comma").cloned()),
            }
            if many.is_none() {
                return self.ends(text, at).then_some(());
            }
            at += usize::from(*many == Some('*'));
        }
        Some(())
    }

    /// `form` with its parts in it; its own tokens stand at `place`, and its `$0` takes all of
    /// `before`.
    fn fill(
        &self,
        form: &Text,
        parts: &[Part],
        place: Span,
        before: &mut TokenStream,
    ) -> Option<TokenStream> {
        let (mut out, mut tokens) = (TokenStream::new(), form.0.iter());
        while let Some(t) = tokens.next() {
            if let TokenTree::Group(g) = t {
                let inner = self.fill(&Text::inside(g), parts, place, before)?;
                out.extend([placed(Group::new(g.delimiter(), inner).into(), place)]);
                continue;
            }
            if sign(Some(t), &['$']).is_none() {
                out.extend([placed(t.clone(), place)]);
                continue;
            }
            let (word, number) = match tokens.next()? {
                TokenTree::Ident(i) if i.to_string() == "root" => {
                    out.extend(self.root.clone());
                    continue;
                }
                TokenTree::Literal(n) => (String::new(), n.to_string()),
                word => match tokens.next()? {
                    TokenTree::Group(g) => (word.to_string(), g.stream().to_string()),
                    _ => return None,
                },
            };
            match number.parse::<usize>().ok()?.checked_sub(1) {
                None => out.extend(std::mem::take(before)),
                Some(n) => self.write(&word, parts.get(n)?, &mut out)?,
            }
        }
        Some(out)
    }
}
