//! **A list of kernels, and what a target takes of it.** A [`KernelList`] is for one shape of model
//! on one number of GPUs. It says where each kernel is right, and names no step size. Which sizes
//! there are, and which kernel is the quicker one at each where several are right, was measured
//! with a model's layers and loads: its target says it, as a [`KernelChoice`], and gets a
//! [`Chosen`] while it compiles.
use super::served::Served;
use coral_plan_schema::family::{
    BuildTokens, BatchBucketRange, KernelChoice, KernelFamily, KernelApplicability, Runs,
};
use coral_plan_schema::kernel::*;

/// A row that alone does its operations, whose places name a part and no step size, and the sizes
/// at which its contract is right.
pub struct Kernel {
    pub(super) served: Served,
    pub(super) right: fn(BatchBucketWire) -> bool,
}

/// One that is right at every size.
pub(super) const fn all(served: Served) -> Kernel {
    Kernel {
        served,
        right: |_| true,
    }
}

/// One for the steps of one token a request, in which every token gives a token.
pub(super) const fn one_row_each(served: Served) -> Kernel {
    Kernel {
        served,
        right: |c| BatchBucketRange::A_TOKEN_A_REQUEST.holds(c),
    }
}

/// One for the steps in which a request may have several rows, as with a prompt or with draft
/// tokens: a table names the rows that give a token.
pub(super) const fn several_rows(served: Served) -> Kernel {
    Kernel {
        served,
        right: |c| !BatchBucketRange::A_TOKEN_A_REQUEST.holds(c),
    }
}

/// The kernels of an entry that they share, by their builds alone, at whatever sizes a target has.
pub(super) const fn at_any<const K: usize>(
    part: PartPatternWire,
    kernels: [(&'static str, BuildTokens); K],
) -> KernelFamily<K> {
    let mut of = [KernelApplicability::always("", BatchBucketRange::ANY); K];
    let mut k = 0;
    while k < K {
        of[k] = KernelApplicability::built(kernels[k].0, kernels[k].1);
        k += 1;
    }
    KernelFamily::among(&[], part, of)
}

/// **One of several kernels that do one operation**: its name in the list, where its contract is
/// right, and its row.
pub(super) struct Alternative {
    pub(super) rules: KernelApplicability,
    pub(super) served: Served,
}

/// The kernel `name`, right at the steps of `right`.
pub(super) const fn alternative(
    name: &'static str,
    right: BatchBucketRange,
    served: Served,
) -> Alternative {
    Alternative {
        rules: KernelApplicability::always(name, right),
        served,
    }
}

/// The same under the name of its entry.
pub(super) const fn entry(
    name: &'static str,
    right: BatchBucketRange,
    served: Served,
) -> Alternative {
    alternative(
        name,
        right,
        Served {
            list: Some(name),
            ..served
        },
    )
}

/// The kernel of the entry `name`, right wherever a build of its list takes the step.
pub(super) const fn by_builds(
    name: &'static str,
    builds: BuildTokens,
    served: Served,
) -> Alternative {
    Alternative {
        rules: KernelApplicability::built(name, builds),
        served: Served {
            list: Some(name),
            ..served
        },
    }
}

/// The kernels that do one operation, or one part of it, among which a target chooses.
pub(super) struct Operation {
    pub(super) part: PartPatternWire,
    pub(super) kernels: &'static [Alternative],
}

/// **The kernels for one shape of model on a number of GPUs.** It names no step size.
pub struct KernelList {
    /// The file that holds it, for a fault's text.
    pub(super) file: &'static str,
    pub(super) devices: u64,
    /// The most requests of a step for which its contracts have room.
    pub(super) requests: u64,
    pub(super) alone: &'static [&'static [Kernel]],
    /// The rows of a drafter's passes, which alone do their operations too.
    pub(super) passes: &'static [Kernel],
    pub(super) operations: &'static [Operation],
    pub(super) layouts: fn() -> Vec<WeightRelayoutKernelWire>,
}

impl KernelList {
    /// **This list with the kernels `of` a drafter's passes**, which run behind a step. A target
    /// names them, since which it needs follows from its drafter. `file` holds that list, for a
    /// fault's text.
    #[must_use]
    pub const fn with_passes(
        &'static self,
        file: &'static str,
        of: &'static [Kernel],
    ) -> KernelList {
        KernelList {
            file,
            passes: of,
            ..*self
        }
    }

    /// The rows that alone do their operations.
    fn alone(&'static self) -> impl Iterator<Item = &'static Kernel> {
        self.alone.iter().copied().flatten().chain(self.passes)
    }

    /// Every row that is right at a step of size `at`, for who asks one by its kernel.
    pub(super) fn rows(
        &'static self,
        at: BatchBucketWire,
    ) -> impl Iterator<Item = &'static Served> {
        let alone = self
            .alone()
            .filter(move |k| (k.right)(at))
            .map(|k| &k.served);
        let others = self
            .operations
            .iter()
            .flat_map(|o| o.kernels)
            .filter(move |k| k.rules.is_supported(at));
        alone.chain(others.map(|k| &k.served))
    }
}

/// The most kernels that do one operation.
const MOST: usize = 12;

/// The rules of the kernels `of`, as a slice is laid while a crate compiles: the first so many.
const fn rules(of: &[Alternative]) -> ([KernelApplicability; MOST], usize) {
    assert!(of.len() <= MOST, "an operation has at most 12 kernels");
    let (mut out, mut k) = (
        [KernelApplicability::always("", BatchBucketRange::ANY); MOST],
        0,
    );
    while k < of.len() {
        out[k] = of[k].rules;
        k += 1;
    }
    (out, k)
}

impl KernelList {
    /// **These kernels as `choice` takes them.**
    ///
    /// # Panics
    /// As the target's crate compiles: a line names no kernel of the list or decides at no size, a
    /// size has more requests than the list's contracts have room for, or at a size several kernels
    /// of one operation are right and no line says which, or a line takes the only ones that are
    /// and gives them other sizes.
    ///
    /// ```compile_fail,E0080
    /// # use coral_kernel_mi210::catalog::{Chosen, H5376_TEXT};
    /// # use coral_plan_schema::family::KernelChoice;
    /// # use coral_plan_schema::kernel::BatchBucketWire;
    /// // Two kernels are right for the products of so few rows.
    /// const TEXT: Chosen = H5376_TEXT.chosen(KernelChoice { classes: &[BatchBucketWire { requests: 1, tokens: 1 }], preferences: &[] });
    /// # let _ = TEXT.catalog();
    /// ```
    #[must_use]
    pub const fn chosen(&'static self, choice: KernelChoice<'static>) -> Chosen {
        let (mut check, mut o) = (choice.check(self.requests), 0);
        while o < self.operations.len() {
            let (rules, len) = rules(self.operations[o].kernels);
            check = check.operation(rules.split_at(len).0, choice.classes);
            o += 1;
        }
        Chosen {
            choice: check.end(),
            list: self,
        }
    }
}

/// **The kernels of a list as a target takes them**: at each of its step sizes one for every
/// operation that any does there.
#[derive(Clone, Copy)]
pub struct Chosen {
    choice: KernelChoice<'static>,
    list: &'static KernelList,
}

/// One of several kernels that do one operation, for a test that asks it wherever its rule says
/// that it is right, also where the target takes another.
pub struct AlternativeKernel {
    /// The GPUs of its plans.
    pub gpus: u64,
    /// Its name, and where it is right.
    pub rules: KernelApplicability,
    /// The target's step sizes.
    pub sizes: Vec<BatchBucketWire>,
    /// Its entry, at one of those where it is right.
    pub entry: KernelEntryWire,
}

impl Chosen {
    /// The step sizes.
    #[must_use]
    pub const fn classes(&self) -> &'static [BatchBucketWire] {
        self.choice.classes
    }

    /// The number of the kernel that does `o` at the step size `at`.
    fn taken(&self, o: &Operation, at: BatchBucketWire) -> Option<usize> {
        let (rules, len) = rules(o.kernels);
        match self.choice.runs(&rules[..len], at) {
            Runs::One(k, _) => Some(k),
            Runs::None | Runs::Several => None,
        }
    }

    /// The names of the kernels that run at a step of up to `requests` requests and `rows` rows,
    /// one for each operation that several can do.
    #[must_use]
    pub fn at(&self, requests: u64, rows: u64) -> Vec<&'static str> {
        let at = BatchBucketWire {
            requests,
            tokens: rows,
        };
        let one = |o: &Operation| self.taken(o, at).map(|k| o.kernels[k].rules.name);
        self.list.operations.iter().filter_map(one).collect()
    }

    /// The catalog of its kernels. A row that gives no entry is left out here, and [`Self::faults`]
    /// names it.
    #[must_use]
    pub fn catalog(&self) -> KernelCatalogWire {
        self.catalog_at(self.choice.classes)
    }

    /// The target's step sizes, and behind them those of a drafter's passes: a row for each request
    /// of a step.
    fn sizes_with_passes(&self) -> Vec<BatchBucketWire> {
        let mut sizes = self.choice.classes.to_vec();
        for c in self.choice.classes {
            let pass = BatchBucketWire {
                requests: c.requests,
                tokens: c.requests,
            };
            if !sizes.contains(&pass) {
                sizes.push(pass);
            }
        }
        sizes
    }

    /// [`Self::catalog`] for a target whose steps are followed by the passes of a drafter with one
    /// row a request: a step of `r` requests, however many rows it has, by passes of `r` rows. So
    /// its kernels cover those sizes too. The plans' own step sizes stay as they are.
    #[must_use]
    pub fn catalog_with_passes(&self) -> KernelCatalogWire {
        self.catalog_at(&self.sizes_with_passes())
    }

    /// The catalog of its kernels, each at those of `sizes` at which it runs.
    fn catalog_at(&self, sizes: &[BatchBucketWire]) -> KernelCatalogWire {
        let alone = self
            .alone(sizes)
            .filter_map(|(k, part, rows)| k.served.entry_at(part, &rows).ok());
        let others = self
            .list
            .operations
            .iter()
            .flat_map(|o| o.kernels.iter().enumerate().map(move |(k, of)| (o, k, of)));
        let others = others.filter_map(|(o, k, of)| {
            let runs = |c: &BatchBucketWire| self.taken(o, *c) == Some(k);
            let rows: Vec<_> = sizes.iter().copied().filter(runs).collect();
            of.served.entry_at(o.part, &rows).ok()
        });
        KernelCatalogWire {
            entries: alone.chain(others).collect(),
            weight_relayouts: (self.list.layouts)(),
            images: Vec::new(),
            batch_buckets: vec![BatchBucketListWire {
                devices: self.list.devices,
                buckets: self.choice.classes.to_vec(),
            }],
        }
    }

    /// The rows that alone do their operations, each with its part and those of `sizes` at which it
    /// is right, where there are any.
    fn alone<'a>(
        &'a self,
        sizes: &'a [BatchBucketWire],
    ) -> impl Iterator<Item = (&'static Kernel, PartPatternWire, Vec<BatchBucketWire>)> + 'a {
        self.list.alone().flat_map(move |k| {
            let rows: Vec<_> = sizes.iter().copied().filter(|c| (k.right)(*c)).collect();
            k.served
                .places
                .iter()
                .filter(|_| !rows.is_empty())
                .map(|p| (k, p.part, rows.clone()))
                .collect::<Vec<_>>()
        })
    }

    /// Why a row gives no entry; none, unless a contract's text or its rule is at fault. A kernel
    /// beside others is asked at every size at which its rule says that it is right, whichever runs
    /// there. It does not say that the rule is true: an entry is made without the facts of a plan.
    #[must_use]
    pub fn faults(&self) -> Vec<String> {
        self.faults_at(self.choice.classes)
    }

    /// [`Self::faults`] for a target that takes [`Self::catalog_with_passes`], whose passes have
    /// sizes that no step of its own has.
    #[must_use]
    pub fn faults_with_passes(&self) -> Vec<String> {
        self.faults_at(&self.sizes_with_passes())
    }

    fn faults_at(&self, sizes: &[BatchBucketWire]) -> Vec<String> {
        let mut out = vec![];
        for (n, (k, part, rows)) in self.alone(sizes).enumerate() {
            if let Err(why) = k.served.entry_at(part, &rows) {
                out.push(format!("{}, row {n}: {why}", self.list.file));
            }
        }
        for (o, k) in self
            .list
            .operations
            .iter()
            .flat_map(|o| o.kernels.iter().map(move |k| (o, k)))
        {
            for c in sizes.iter().filter(|c| k.rules.is_supported(**c)) {
                if let Err(why) = k.served.entry_at(o.part, std::slice::from_ref(c)) {
                    let name = k.rules.name;
                    out.push(format!(
                        "{}, {name} at {} requests, {} rows: {why}",
                        self.list.file, c.requests, c.tokens
                    ));
                }
            }
        }
        out
    }

    /// Every kernel that does an operation beside others.
    ///
    /// # Errors
    /// One that has no entry, or is right at no size of the target.
    pub fn alternatives(&self) -> Result<Vec<AlternativeKernel>, String> {
        let one = |o: &Operation, k: &Alternative| {
            let size = self
                .choice
                .classes
                .iter()
                .find(|c| k.rules.is_supported(**c))
                .ok_or("it is right at no step")?;
            let entry = k.served.entry_at(o.part, std::slice::from_ref(size))?;
            Ok(AlternativeKernel {
                gpus: self.list.devices,
                rules: k.rules,
                sizes: self.choice.classes.to_vec(),
                entry,
            })
        };
        let all = self
            .list
            .operations
            .iter()
            .flat_map(|o| o.kernels.iter().map(move |k| (o, k)));
        all.map(|(o, k)| one(o, k).map_err(|why: &str| format!("{}: {why}", k.rules.name)))
            .collect()
    }
}

#[cfg(test)]
#[path = "choice_tests.rs"]
mod tests;
