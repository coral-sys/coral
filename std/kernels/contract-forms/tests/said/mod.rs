//! Builders that say how they were called, by the names and the arguments of
//! `coral_plan_contract_builders`.
mod world;
pub use world::*;
use std::ops::Deref;

pub struct Num(String);
pub struct Cond(String);
pub struct When(String);
pub struct Facts(pub Vec<String>);
pub struct Family(String);
pub struct NamedSlot(String);
pub struct Given(String);
pub struct Rows(String);
pub struct ViewOf(String);
pub struct Cell(String);
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Binary(pub &'static str);
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NamedBuilds {
    pub said: &'static str,
    pub each: bool,
    pub all: &'static [&'static Binary],
}
#[derive(Clone, Copy)]
pub struct NumFormat(pub &'static str);
#[derive(Clone, Copy)]
pub struct LiveCount(pub &'static str);
#[derive(Clone, Copy)]
pub struct Size(&'static str);
#[derive(Clone, Copy)]
pub struct Var(usize);
#[derive(Clone, Copy)]
pub struct Buf(pub &'static str);
#[derive(Clone, Copy)]
pub struct LaunchRef(&'static str);
#[derive(Clone, Copy)]
pub struct Value(usize);
#[derive(Clone, Copy)]
pub struct ParamIxWire(pub u64);

pub const bf16: NumFormat = NumFormat("bf16");
pub const i32: NumFormat = NumFormat("i32");
pub const i64: NumFormat = NumFormat("i64");

/// What a text names, as it is said.
pub trait Said {
    fn said(&self) -> String;
}
macro_rules! said {
    ($($t:ty)*) => { $(impl Said for $t { fn said(&self) -> String { self.0.to_string() } })* };
}
said!(Num Cond When LiveCount Size Buf Given);
impl Said for Var {
    fn said(&self) -> String {
        format!("c{}", self.0)
    }
}
impl Said for usize {
    fn said(&self) -> String {
        self.to_string()
    }
}
impl Said for i32 {
    fn said(&self) -> String {
        self.to_string()
    }
}
macro_rules! signs {
    ($($name:ident $of:ident $sign:literal)*) => { $(pub fn $name(a: impl Said, b: impl Said) -> $of { $of(format!("({} {} {})", a.said(), $sign, b.said())) })* };
}
signs!(add Num "+" sub Num "-" mul Num "*" div Num "/" rem Num "%" le Cond "<=" lt Cond "<" eq Cond "==" and Cond "&&" implies When "==>");
pub fn neg(a: impl Said) -> Num {
    Num(format!("(-{})", a.said()))
}
pub fn size(f: NumFormat) -> usize {
    if f.0 == "bf16" {
        2
    } else {
        8
    }
}
pub fn code(f: NumFormat) -> Num {
    Num(format!("code({})", f.0))
}
pub fn num(x: impl Said) -> Num {
    Num(x.said())
}
pub fn dim(x: impl Said) -> Num {
    Num(x.said())
}
pub fn word(x: impl Said) -> Option<Num> {
    Some(Num(x.said()))
}
pub struct LaunchBuild(&'static str);
#[derive(Clone, Copy)]
pub enum Builds {
    One(&'static Binary),
    Each(&'static [&'static Binary]),
}
pub fn one(_: &mut Builder, of: Builds) -> LaunchBuild {
    match of {
        Builds::One(x) => LaunchBuild(x.0),
        Builds::Each(_) => LaunchBuild("a list"),
    }
}
pub fn plus_bytes(x: impl Said, n: impl Said) -> Given {
    Given(format!("{} + {} bytes", x.said(), n.said()))
}
pub fn live_rows(x: Buf) -> ViewOf {
    ViewOf(format!("live_rows {}", x.0))
}
pub fn in_port(x: Buf) -> ViewOf {
    live_rows(x)
}
pub trait IntoFacts {
    fn facts(self) -> Facts;
}
impl IntoFacts for Facts {
    fn facts(self) -> Facts {
        self
    }
}
macro_rules! alone {
    ($($t:ident)*) => { $(impl IntoFacts for $t { fn facts(self) -> Facts { Facts(vec![format!("all [] {}", self.0)]) } })* };
}
alone!(Cond When);
pub fn fact(x: impl IntoFacts) -> Facts {
    x.facts()
}
pub fn rows_of(n: impl Said, held: impl Said, most: impl Said) -> Rows {
    Rows(format!(
        "{} of {} <= {}",
        n.said(),
        held.said(),
        most.said()
    ))
}
pub fn slot(name: &str, x: impl Said) -> NamedSlot {
    NamedSlot(format!("slot {name}: {}", x.said()))
}
pub fn seen(x: Buf) -> Given {
    Given(format!("&{}", x.0))
}
pub fn written(x: Buf) -> Given {
    Given(format!("&mut {}", x.0))
}
pub fn null() -> Given {
    Given("null".into())
}

pub struct Bounds(Vec<String>);
pub fn bounds() -> Bounds {
    Bounds(vec![])
}
impl Bounds {
    pub fn below(&mut self, n: impl Said) -> Var {
        self.0.push(n.said());
        Var(self.0.len() - 1)
    }
    pub fn split(&mut self, x: impl Said, by: usize) -> (Var, Var) {
        (
            self.below(num(format!("{}/{by}", x.said()).len())),
            self.below(by),
        )
    }
    fn of(&self, x: impl Said) -> String {
        format!(
            "[{}] {}",
            self.0
                .iter()
                .enumerate()
                .map(|(i, n)| format!("c{i} < {n}"))
                .collect::<Vec<_>>()
                .join(", "),
            x.said()
        )
    }
    pub fn forall(self, x: impl Said) -> Facts {
        Facts(vec![format!("all {}", self.of(x))])
    }
    pub fn distinct(self, x: impl Said) -> Facts {
        Facts(vec![format!("distinct {}", self.of(x))])
    }
    pub fn term(self, x: impl Said) -> Family {
        Family(self.of(x))
    }
    pub fn view(self, c: Cell) -> ViewOf {
        ViewOf(self.of(num(Buf(c.0.leak()))))
    }
}
pub fn apart(a: Family, b: Family) -> Facts {
    Facts(vec![format!("apart {} | {}", a.0, b.0)])
}
pub fn facts(all: Vec<Facts>) -> Facts {
    Facts(all.into_iter().flat_map(|f| f.0).collect())
}
pub fn rows(x: Buf, n: impl Said) -> ViewOf {
    ViewOf(format!("rows {} {}", x.0, n.said()))
}
impl ViewOf {
    pub fn live(self, c: Cond) -> Self {
        ViewOf(format!("{} live {}", self.0, c.0))
    }
    pub fn members(self, n: impl Said) -> Self {
        ViewOf(format!("{} members {}", self.0, n.said()))
    }
    pub fn only(self, c: Cond) -> Self {
        ViewOf(format!("{} only {}", self.0, c.0))
    }
}
fn joined(all: Vec<Num>) -> String {
    all.into_iter().map(|x| x.0).collect::<Vec<_>>().join(", ")
}
impl Buf {
    fn made(b: &mut Builder, name: &'static str, what: String) -> Buf {
        b.0.push(what);
        Buf(name)
    }
    pub fn input(b: &mut Builder, name: &'static str, f: NumFormat, sides: Vec<Num>) -> Buf {
        Buf::made(b, name, format!("input {name} {} [{}]", f.0, joined(sides)))
    }
    pub fn facts(b: &mut Builder, name: &'static str, f: NumFormat, sides: Vec<Num>) -> Buf {
        Buf::made(b, name, format!("facts {name} {} [{}]", f.0, joined(sides)))
    }
    pub fn pool(b: &mut Builder, name: &'static str, f: NumFormat, pages: impl Said) -> Buf {
        Buf::made(b, name, format!("pool {name} {} [{}]", f.0, pages.said()))
    }
    pub fn table(
        b: &mut Builder,
        name: &'static str,
        f: NumFormat,
        rows: Rows,
        width: impl Said,
    ) -> Buf {
        Buf::made(
            b,
            name,
            format!("table {name} {} [{}, {}]", f.0, rows.0, width.said()),
        )
    }
    /// The name says the stride.
    pub fn input_apart(
        b: &mut Builder,
        name: &'static str,
        f: NumFormat,
        sides: Vec<Num>,
        n: usize,
    ) -> Buf {
        Buf::made(
            b,
            format!("{name}@{n}").leak(),
            format!("input {name} {} [{}] {n} apart", f.0, joined(sides)),
        )
    }
    pub fn is(self, _: &mut Builder, f: NumFormat, sides: Vec<Num>) -> Buf {
        assert!(!f.0.is_empty() && !sides.is_empty());
        self
    }
    pub fn is_table(self, _: &mut Builder, f: NumFormat, rows: Rows, width: impl Said) -> Buf {
        assert!(!f.0.is_empty() && !rows.0.is_empty() && !width.said().is_empty());
        self
    }
    pub fn at(&self, i: impl Said) -> Num {
        Num(format!("{}[{}]", self.0, i.said()))
    }
    pub fn byte(&self, i: impl Said) -> Cell {
        Cell(format!("{}[{}]", self.0, i.said()))
    }
}
impl LiveCount {
    pub fn size(&self) -> Size {
        Size(self.0.to_uppercase().leak())
    }
}

/// The counts of a part: each is asked by the name of its size.
pub struct PartCounts;
impl PartCounts {
    pub fn none() -> PartCounts {
        PartCounts
    }
    pub fn live(&mut self, _: &mut Builder, name: &'static str, n: LiveCount, _: usize) -> Size {
        assert!(!name.is_empty());
        n.size()
    }
}

#[derive(Default)]
pub struct Builder(pub Vec<String>);
impl Builder {
    pub fn live(&mut self, n: &'static str, size: &str, least: usize) -> LiveCount {
        self.0.push(format!("live {n} {least} <= {size}"));
        LiveCount(n)
    }
    pub fn param(&mut self, n: &'static str) -> LiveCount {
        self.0.push(format!("param {n}"));
        LiveCount(n)
    }
    pub fn launch(
        &mut self,
        grid: Vec<Num>,
        build: &LaunchBuild,
        slots: Vec<NamedSlot>,
    ) -> LaunchRef {
        self.0
            .push(format!("launch [{}] {}", joined(grid), build.0));
        self.0.extend(slots.into_iter().map(|s| s.0));
        LaunchRef("l")
    }
    pub fn requires_at(&mut self, l: LaunchRef, f: Facts) {
        self.0
            .extend(f.0.into_iter().map(|f| format!("requires {}: {f}", l.0)));
    }
    pub fn requires_for_value_at(&mut self, l: LaunchRef, f: Facts) {
        self.0.extend(
            f.0.into_iter()
                .map(|f| format!("requires for the value {}: {f}", l.0)),
        );
    }
    pub fn requires(&mut self, f: impl IntoFacts) {
        self.0
            .extend(f.facts().0.into_iter().map(|f| format!("requires: {f}")));
    }
    pub fn ensures_at(&mut self, l: LaunchRef, f: Facts) {
        self.0
            .extend(f.0.into_iter().map(|f| format!("ensures {}: {f}", l.0)));
    }
    pub fn reads_at(&mut self, l: LaunchRef, v: ViewOf) {
        self.0.push(format!("reads {}: {}", l.0, v.0));
    }
    pub fn writes_at(&mut self, l: LaunchRef, v: ViewOf) {
        self.0.push(format!("writes {}: {}", l.0, v.0));
    }
    pub fn masked_none(&mut self) {
        self.0.push("masked none".into());
    }
    pub fn in_ranges(&mut self) {
        self.0.push("in_ranges".into());
    }
    pub fn checks(&mut self, c: Cond) {
        self.0.push(format!("checks {}", c.0));
    }
    pub fn items(&mut self, n: impl Said) {
        self.0.push(format!("items {}", n.said()));
    }
    pub fn port(&mut self, v: ViewOf) -> Value {
        self.0.push(format!("port {}", v.0));
        Value(self.0.len())
    }
    pub fn store(&mut self, v: ViewOf, name: &str, words: Vec<Option<Num>>, of: Value) {
        let words = words
            .into_iter()
            .map(|w| w.map_or("any".into(), |w| w.0))
            .collect::<Vec<_>>()
            .join(", ");
        self.0
            .push(format!("store {} = {name} [{words}] of line {}", v.0, of.0));
    }
}

/// A row at the sizes of a caller, and what its text said.
pub struct Variant<R> {
    pub row: R,
    pub asked: AskedSizes,
    pub said: Vec<String>,
}
#[derive(Debug, PartialEq)]
pub struct AskedSizes(pub Vec<(u64, Option<usize>)>);
impl AskedSizes {
    pub fn nothing() -> AskedSizes {
        AskedSizes(vec![])
    }
    pub fn live(mut self, n: ParamIxWire, most: usize) -> AskedSizes {
        self.0.push((n.0, Some(most)));
        self
    }
    pub fn param(mut self, n: ParamIxWire) -> AskedSizes {
        self.0.push((n.0, None));
        self
    }
}
impl<R> Deref for Variant<R> {
    type Target = R;
    fn deref(&self) -> &R {
        &self.row
    }
}
pub type WhyNot = &'static str;
#[derive(PartialEq, Debug)]
pub enum Gpus {
    One,
    Alike(usize),
    Together(usize),
}
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(dead_code, reason = "the builders' own ask for a row alone")]
pub enum Saying {
    RowAlone,
    Whole,
}
pub struct Contract<R> {
    pub name: &'static str,
    pub sizes: &'static [&'static str],
    pub numbers: &'static [&'static str],
    pub say: fn(&mut Builder, usize, Saying) -> Option<R>,
    pub gpus: fn(&R) -> Gpus,
}
impl<R: Copy> Contract<R> {
    pub fn variant(&self, i: usize, asked: AskedSizes) -> Result<Variant<R>, WhyNot> {
        let mut b = Builder::default();
        let row = (self.say)(&mut b, i, Saying::Whole).ok_or("no such variant")?;
        b.0.push(format!("{} on {:?}", self.name, (self.gpus)(&row)));
        Ok(Variant {
            row,
            asked,
            said: b.0,
        })
    }
    pub fn said(&self, i: u64, args: &[i64]) -> Result<DeclaredWire, WhyNot> {
        let heads = (args.len(), self.sizes, self.numbers);
        assert_eq!(
            heads,
            (
                3,
                &["ROWS", "REQS", "PAGES"][..],
                &["tokens", "requests", "pages", "slots"][..]
            )
        );
        Ok(DeclaredWire(
            self.variant(i as usize, AskedSizes::nothing())?.said,
        ))
    }
}
pub struct DeclaredWire(pub Vec<String>);
pub struct DeclaredText {
    pub name: &'static str,
    pub declared: fn(u64, &[i64]) -> Option<DeclaredWire>,
    pub builds: &'static [NamedBuilds],
}
