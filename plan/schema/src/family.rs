//! **Which kernel of a card runs at a step, where several do the same operation.** A
//! [`KernelFamily`] lists them in order, each with two rules of plain data: at which steps its
//! contract holds ([`KernelApplicability::is_supported`]) and at which of those the card takes it
//! before the ones behind it ([`KernelApplicability::preferred`]). The first that is both runs: of
//! two that are, the place in the list alone decides.
//!
//! The rules become the [`EntryPlace`]s of the catalog's entries while the kernel crate compiles,
//! so neither a start nor a step pays for them. A step size at which no kernel runs, and a kernel
//! that runs at no step size, do not compile:
//!
//! ```
//! # use coral_plan_schema::{kernel::{PartPatternWire, BatchBucketWire}, family::{KernelFamily, KernelApplicability, BatchBucketRange}};
//! const SIZES: [BatchBucketWire; 2] = [BatchBucketWire { requests: 1, tokens: 1 }, BatchBucketWire { requests: 8, tokens: 64 }];
//! const FAST: KernelApplicability = KernelApplicability::always("fast", BatchBucketRange::A_TOKEN_A_REQUEST);
//! const ANY: KernelApplicability = KernelApplicability::always("any", BatchBucketRange::ANY);
//! const BOTH: KernelFamily<2> = KernelFamily::of(&SIZES, PartPatternWire::Whole, [FAST, ANY]);
//! # let _ = BOTH;
//! ```
//!
//! Without the second one the step of 64 rows has no kernel:
//!
//! ```compile_fail,E0080
//! # use coral_plan_schema::{kernel::{PartPatternWire, BatchBucketWire}, family::{KernelFamily, KernelApplicability, BatchBucketRange}};
//! # const SIZES: [BatchBucketWire; 2] = [BatchBucketWire { requests: 1, tokens: 1 }, BatchBucketWire { requests: 8, tokens: 64 }];
//! # const FAST: KernelApplicability = KernelApplicability::always("fast", BatchBucketRange::A_TOKEN_A_REQUEST);
//! const ONE: KernelFamily<1> = KernelFamily::of(&SIZES, PartPatternWire::Whole, [FAST]);
//! # let _ = ONE;
//! ```
//!
//! and in the other order the first one takes every step, so the second never runs:
//!
//! ```compile_fail,E0080
//! # use coral_plan_schema::{kernel::{PartPatternWire, BatchBucketWire}, family::{KernelFamily, KernelApplicability, BatchBucketRange}};
//! # const SIZES: [BatchBucketWire; 2] = [BatchBucketWire { requests: 1, tokens: 1 }, BatchBucketWire { requests: 8, tokens: 64 }];
//! # const FAST: KernelApplicability = KernelApplicability::always("fast", BatchBucketRange::A_TOKEN_A_REQUEST);
//! # const ANY: KernelApplicability = KernelApplicability::always("any", BatchBucketRange::ANY);
//! const TURNED: KernelFamily<2> = KernelFamily::of(&SIZES, PartPatternWire::Whole, [ANY, FAST]);
//! # let _ = TURNED;
//! ```
//!
//! Where the order of a list is not to decide, an application does: a [`KernelChoice`] has its step
//! sizes, and says which kernel runs where several are right. It is checked against the card's
//! kernels while the application compiles ([`KernelChoice::check`]).
//!
//! **Trusted with nothing**, as the rest of a catalog: a plan with a kernel that is not right at
//! its step is refused by the plan verifier, and one whose contract no kernel of the target
//! declares by the check of the declarations.
use crate::binary::{constant, Binary};
use crate::contract_entry::EntryPlace;
use crate::kernel::{PartPatternWire, BatchBucketWire};

/// The rows that a build of a list takes: more than the first, up to the second.
#[track_caller]
#[allow(
    clippy::panic,
    reason = "runs only in a `const` of a contract, so it is a compile error"
)]
const fn span_(b_: &Binary) -> (usize, usize) {
    match b_.picks {
        [rows_] => {
            let n_ = constant(b_, rows_);
            assert!(n_ > 0, "a build of the list takes no size");
            (n_ - 1, n_)
        }
        [low_, high_] => (constant(b_, low_), constant(b_, high_)),
        _ => {
            panic!("the table does not say which rows a build of the list takes")
        }
    }
}

/// **A set of step sizes**, by the most requests of a step and its most rows over all of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BatchBucketRange {
    /// From so many requests to so many, both among them.
    pub requests: (u64, u64),
    /// The same of the rows.
    pub tokens: (u64, u64),
    /// Only steps in which each request has one row.
    pub a_token_a_request: bool,
}

impl BatchBucketRange {
    /// Every step.
    pub const ANY: BatchBucketRange = BatchBucketRange {
        requests: (0, u64::MAX),
        tokens: (0, u64::MAX),
        a_token_a_request: false,
    };
    /// Every step in which each request has one row: a token of each.
    pub const A_TOKEN_A_REQUEST: BatchBucketRange = BatchBucketRange {
        a_token_a_request: true,
        ..BatchBucketRange::ANY
    };

    /// Those of `self` with `from` to `to` requests.
    #[must_use]
    pub const fn with_requests(self, from: u64, to: u64) -> BatchBucketRange {
        BatchBucketRange {
            requests: (from, to),
            ..self
        }
    }

    /// Those of `self` with `from` to `to` rows.
    #[must_use]
    pub const fn with_tokens(self, from: u64, to: u64) -> BatchBucketRange {
        BatchBucketRange {
            tokens: (from, to),
            ..self
        }
    }

    /// Whether the step size `of` is in the set.
    #[must_use]
    pub const fn holds(&self, of: BatchBucketWire) -> bool {
        let (requests, rows) = (of.requests, of.tokens);
        self.requests.0 <= requests
            && requests <= self.requests.1
            && self.tokens.0 <= rows
            && rows <= self.tokens.1
            && (!self.a_token_a_request || requests == rows)
    }
}

/// **How many rows a kernel's builds take, by the builds' own table** ([`Binary::picks`]), so that
/// no rule names a number of theirs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BuildTokens {
    /// No build of the kernel is made for a number of rows.
    Any,
    /// Each build of the list is for some numbers of rows, and the kernel is over every row of the
    /// step.
    OfTokens(&'static [&'static Binary]),
    /// The same for a kernel over the rows that a table of picks names, one a request.
    OfPicks(&'static [&'static Binary]),
}

impl BuildTokens {
    /// Whether a build of the list takes the step size `of`.
    const fn take(&self, of: BatchBucketWire) -> bool {
        let (builds, rows) = match *self {
            BuildTokens::Any => return true,
            BuildTokens::OfTokens(builds) => (builds, of.tokens),
            BuildTokens::OfPicks(builds) => (builds, of.requests),
        };
        let mut i = 0;
        while i < builds.len() {
            let (low, high) = span_(builds[i]);
            if (low as u64) < rows && rows <= high as u64 {
                return true;
            }
            i += 1;
        }
        false
    }
}

/// **A kernel of a family, and its two rules.**
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KernelApplicability {
    /// Its catalog entry's name, without the card's, or its own name where several share an entry.
    pub name: &'static str,
    /// The steps that its contract admits, but for what its builds take. A limit of the kernel,
    /// never of its speed. It may say less than the contract admits, as the range that a vendor
    /// takes a tile for, and never more.
    pub supported: BatchBucketRange,
    /// What its builds take.
    pub builds: BuildTokens,
    /// The steps at which the card takes it before the kernels behind it, where it is right. A
    /// matter of speed, or of what the vendor takes.
    pub preferred: BatchBucketRange,
}

impl KernelApplicability {
    /// One that is taken wherever it is right.
    #[must_use]
    pub const fn always(name: &'static str, right: BatchBucketRange) -> KernelApplicability {
        KernelApplicability {
            name,
            supported: right,
            builds: BuildTokens::Any,
            preferred: BatchBucketRange::ANY,
        }
    }

    /// One that is right wherever a build of its list takes the step, and taken there.
    #[must_use]
    pub const fn built(name: &'static str, builds: BuildTokens) -> KernelApplicability {
        KernelApplicability {
            name,
            supported: BatchBucketRange::ANY,
            builds,
            preferred: BatchBucketRange::ANY,
        }
    }

    /// Whether the kernel is right at a step size: by its contract, and by its builds.
    #[must_use]
    pub const fn is_supported(&self, of: BatchBucketWire) -> bool {
        self.supported.holds(of) && self.builds.take(of)
    }

    /// Whether it is right at a step size and taken there, if no kernel before it is.
    #[must_use]
    pub const fn is_eligible(&self, of: BatchBucketWire) -> bool {
        self.is_supported(of) && self.preferred.holds(of)
    }
}

/// The most step sizes of a family.
const MOST: usize = 40;

/// Some step sizes, in their order.
#[derive(Clone, Copy, Debug)]
pub struct BatchBucketSet {
    /// The first `len` of them.
    entries: [BatchBucketWire; MOST],
    len: usize,
}

impl BatchBucketSet {
    /// None yet.
    pub const NONE: BatchBucketSet = BatchBucketSet {
        entries: [BatchBucketWire {
            requests: 0,
            tokens: 0,
        }; MOST],
        len: 0,
    };

    /// One more, behind the others.
    ///
    /// # Panics
    /// There are 40 already.
    pub const fn add(&mut self, size: BatchBucketWire) {
        assert!(self.len < MOST, "a family has at most 40 step sizes");
        self.entries[self.len] = size;
        self.len += 1;
    }

    /// Those of `sizes` that `rule` holds of, and the others. It says of what kind a step is, as
    /// whether every row gives a word, and nothing of what a kernel can do there: a kernel refuses
    /// by its contract a size that it has no build for.
    ///
    /// # Panics
    /// As its crate compiles: there are more than 40.
    #[must_use]
    pub const fn parted(sizes: &[BatchBucketWire], rule: BatchBucketRange) -> [BatchBucketSet; 2] {
        let mut out = [BatchBucketSet::NONE; 2];
        let mut i = 0;
        while i < sizes.len() {
            out[if rule.holds(sizes[i]) { 0 } else { 1 }].add(sizes[i]);
            i += 1;
        }
        out
    }

    /// The sizes.
    #[must_use]
    pub const fn sizes(&self) -> &[BatchBucketWire] {
        self.entries.split_at(self.len).0
    }
}

/// **The kernels that do one operation on a card, or one part of it, at the step sizes of its
/// plans.**
#[derive(Clone, Copy, Debug)]
pub struct KernelFamily<const K: usize> {
    /// The kernels, in the order in which they are asked.
    pub kernels: [KernelApplicability; K],
    part: PartPatternWire,
    all: BatchBucketSet,
    /// The step sizes of each kernel.
    each: [BatchBucketSet; K],
}

impl<const K: usize> KernelFamily<K> {
    /// The family of `kernels` at `sizes`, for `part` of the operation. It answers for `sizes`
    /// alone: a size that is not among them has no plan.
    ///
    /// # Panics
    /// As its crate compiles: two kernels have one name, at a size no kernel runs, a kernel runs at
    /// none, or there are more than 40 sizes.
    #[must_use]
    pub const fn of(
        sizes: &[BatchBucketWire],
        part: PartPatternWire,
        kernels: [KernelApplicability; K],
    ) -> KernelFamily<K> {
        let out = KernelFamily::among(sizes, part, kernels);
        let mut k = 0;
        while k < K {
            assert!(
                out.each[k].len > 0,
                "a kernel of the family runs at no step size of its plans"
            );
            k += 1;
        }
        out
    }

    /// The same for the kernels of a family at the sizes of a server that has no use for some of
    /// them: their places are empty.
    ///
    /// # Panics
    /// As [`KernelFamily::of`], but for a kernel that runs at no size.
    #[must_use]
    pub const fn among(
        sizes: &[BatchBucketWire],
        part: PartPatternWire,
        kernels: [KernelApplicability; K],
    ) -> KernelFamily<K> {
        let mut k = 0;
        while k < K {
            let mut before = 0;
            while before < k {
                assert!(
                    !same(kernels[before].name, kernels[k].name),
                    "two kernels of the family have one name"
                );
                before += 1;
            }
            k += 1;
        }
        let mut out = KernelFamily {
            kernels,
            part,
            all: BatchBucketSet::NONE,
            each: [BatchBucketSet::NONE; K],
        };
        let mut i = 0;
        while i < sizes.len() {
            let k = first(&kernels, sizes[i]);
            assert!(
                k < K,
                "no kernel of the family runs at a step size of its plans"
            );
            out.all.add(sizes[i]);
            out.each[k].add(sizes[i]);
            i += 1;
        }
        out
    }

    /// The name of the kernel that the rules give a step size, also one that no plan has; none
    /// where no kernel runs.
    #[must_use]
    pub const fn at(&self, of: BatchBucketWire) -> Option<&'static str> {
        let k = first(&self.kernels, of);
        if k < K {
            Some(self.kernels[k].name)
        } else {
            None
        }
    }

    /// Where the family serves, by one kernel or another: for an entry that several of them share.
    #[must_use]
    pub const fn coverage(&'static self) -> EntryPlace {
        EntryPlace {
            buckets: self.all.sizes(),
            part: self.part,
        }
    }

    /// Every kernel's name with where it serves, in their order.
    #[must_use]
    pub fn coverage_by_kernel(&'static self) -> [(&'static str, EntryPlace); K] {
        self.kernels.map(|k| (k.name, self.coverage_of(k.name)))
    }

    /// **Where the kernel `name` serves**, for its catalog entry.
    ///
    /// # Panics
    /// As its crate compiles: the family has no kernel of the name.
    #[must_use]
    pub const fn coverage_of(&'static self, name: &str) -> EntryPlace {
        let mut k = 0;
        while k < K && !same(self.kernels[k].name, name) {
            k += 1;
        }
        assert!(k < K, "the family has no kernel of this name");
        EntryPlace {
            buckets: self.each[k].sizes(),
            part: self.part,
        }
    }
}

/// The place of the first of `kernels` that runs at the step size `of`; their number where none
/// does.
const fn first(kernels: &[KernelApplicability], of: BatchBucketWire) -> usize {
    let mut k = 0;
    while k < kernels.len() && !kernels[k].is_eligible(of) {
        k += 1;
    }
    k
}

/// Whether two names are one, in const code.
const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The step sizes of an application, and the order of the kernels that are right at one.
#[derive(Clone, Copy, Debug, Default)]
pub struct KernelChoice<'a> {
    /// Its step sizes, in the order of its plans.
    pub classes: &'a [BatchBucketWire],
    /// Kernels by their names in the card's list, each with step sizes. Of the kernels that do one
    /// operation, that of the first line here runs that is right at a size and has it among its
    /// own. One that is named nowhere runs where no line speaks. A kernel may have two lines.
    pub preferences: &'a [(&'static str, BatchBucketRange)],
}

/// The most lines of a choice.
const LINES: usize = 32;

/// Which kernel of an operation runs at a step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Runs {
    /// None of the kernels that do the operation is right there, or none is taken.
    None,
    /// The kernel of this number, by the line of this one, or by none.
    One(usize, Option<usize>),
    /// Several are right, and no line says which.
    Several,
}

impl<'a> KernelChoice<'a> {
    /// That of an application for whose kernels there is nothing to choose, by its step sizes
    /// alone.
    #[must_use]
    pub const fn of_sizes(classes: &'a [BatchBucketWire]) -> KernelChoice<'a> {
        KernelChoice {
            classes,
            preferences: &[],
        }
    }

    /// The kernel of `of`, those that do one operation, that runs at the size `at`.
    #[must_use]
    pub const fn runs(&self, of: &[KernelApplicability], at: BatchBucketWire) -> Runs {
        let mut line = 0;
        while line < self.preferences.len() {
            let (name, steps) = &self.preferences[line];
            if steps.holds(at) {
                let mut k = 0;
                while k < of.len() {
                    if same(of[k].name, name) && of[k].is_supported(at) {
                        return Runs::One(k, Some(line));
                    }
                    k += 1;
                }
            }
            line += 1;
        }
        let (mut found, mut k) = (Runs::None, 0);
        while k < of.len() {
            if of[k].is_supported(at) && !self.names(of[k].name) {
                found = match found {
                    Runs::None => Runs::One(k, None),
                    _ => Runs::Several,
                };
            }
            k += 1;
        }
        found
    }

    /// Whether a line names `kernel`.
    const fn names(&self, kernel: &str) -> bool {
        let mut line = 0;
        while line < self.preferences.len() {
            if same(self.preferences[line].0, kernel) {
                return true;
            }
            line += 1;
        }
        false
    }

    /// The start of a check of this choice against the operations of a card's list, whose contracts
    /// have room for `requests` requests: each goes through [`ChoiceCheck::operation`], and
    /// [`ChoiceCheck::end`] gives the choice back.
    ///
    /// # Panics
    /// As the application compiles: a step size has more requests, or there are too many lines.
    #[must_use]
    pub const fn check(self, requests: u64) -> ChoiceCheck<'a> {
        assert!(
            self.preferences.len() <= LINES,
            "a choice has at most 32 lines"
        );
        let mut c = 0;
        while c < self.classes.len() {
            assert!(
                self.classes[c].requests <= requests,
                "a step size has more requests than the list has room for"
            );
            c += 1;
        }
        ChoiceCheck {
            choice: self,
            named: [false; LINES],
            decides: [false; LINES],
        }
    }
}

/// A choice under check: which of its lines name a kernel and decide at a size of the operations
/// seen so far.
#[derive(Clone, Copy, Debug)]
pub struct ChoiceCheck<'a> {
    choice: KernelChoice<'a>,
    named: [bool; LINES],
    decides: [bool; LINES],
}

impl<'a> ChoiceCheck<'a> {
    /// The same after one operation more, which the kernels `of` do at the step sizes `at`: those
    /// of the choice, or the ones of them that have the operation.
    ///
    /// # Panics
    /// As the application compiles: at a step size several of them are right and no line says
    /// which, or a line takes the only ones that are and gives them other sizes.
    #[must_use]
    pub const fn operation(
        mut self,
        of: &[KernelApplicability],
        at: &[BatchBucketWire],
    ) -> ChoiceCheck<'a> {
        let mut c = 0;
        while c < at.len() {
            let at = at[c];
            let runs = self.choice.runs(of, at);
            assert!(
                !matches!(runs, Runs::Several),
                "several kernels are right at a step size, and no line says which runs"
            );
            assert!(
                !matches!(runs, Runs::None) || !any_right(of, at),
                "no kernel is taken at a step size where one is right"
            );
            if let Runs::One(_, Some(line)) = runs {
                self.decides[line] = true;
            }
            c += 1;
        }
        let mut line = 0;
        while line < self.choice.preferences.len() {
            let mut k = 0;
            while k < of.len() {
                if same(of[k].name, self.choice.preferences[line].0) {
                    self.named[line] = true;
                }
                k += 1;
            }
            line += 1;
        }
        self
    }

    /// The choice, once every operation was asked.
    ///
    /// # Panics
    /// As the application compiles: a line names no kernel of the list, or decides at no size.
    #[must_use]
    pub const fn end(self) -> KernelChoice<'a> {
        let mut line = 0;
        while line < self.choice.preferences.len() {
            assert!(self.named[line], "a line names no kernel of the list");
            assert!(self.decides[line], "a line decides at no step size");
            line += 1;
        }
        self.choice
    }
}

const fn any_right(of: &[KernelApplicability], at: BatchBucketWire) -> bool {
    let mut k = 0;
    while k < of.len() {
        if of[k].is_supported(at) {
            return true;
        }
        k += 1;
    }
    false
}
