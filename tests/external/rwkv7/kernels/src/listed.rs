//! A model's own kernels as Coral's catalog and its simulated device take them: a [`Kernel`] says
//! which operators it computes, and its contract, its code and its place in the catalog follow.
use coral_plan_schema::declared::OpModeWire;
use crate::contract::{contract, Covered, Lies};
use coral_simulated_driver::device::CpuKernel;
use coral_plan_schema::kernel::{
    KernelBuild, BuiltWire, BatchBucketListWire, CodeImageWire, CoversWire, ItemFormWire,
    KernelCatalogWire, KernelEntryWire, NeedWire, OpPatternWire, PartPatternWire, BatchBucketWire,
    StepsWire, WordRuleWire,
};
use coral_tcb::digest::sha256;
use rwkv7_ops::shaped::Meaning;

/// One operator as a kernel takes it: its id, the lengths that its words give, how many words it
/// has, and how each input lies.
pub struct Takes {
    pub id: fn() -> &'static str,
    pub sizes: fn(&[u64]) -> Option<(Vec<u64>, u64)>,
    pub words: usize,
    pub lies: &'static [Lies],
}

/// The operator `M`.
pub const fn takes<M: Meaning>(words: usize, lies: &'static [Lies]) -> Takes {
    Takes {
        id: M::name_exec,
        sizes: M::sizes,
        words,
        lies,
    }
}

impl Takes {
    /// Where the catalog has it.
    pub fn pattern(&self) -> OpPatternWire {
        OpPatternWire {
            mode: OpModeWire::Compute,
            steps: StepsWire::All,
            op: (self.id)().to_string(),
            words: vec![WordRuleWire::Any; self.words],
            len: WordRuleWire::Any,
        }
    }
}

/// One kernel: the operators that it computes, in the graph's order, and the text of its functions.
/// Its code is its name and that text.
pub struct Kernel {
    pub name: &'static str,
    pub source: &'static [&'static str],
    pub run: CpuKernel,
    pub covers: &'static [Takes],
    pub build: fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>,
}

impl Kernel {
    fn image(&self) -> Vec<u8> {
        [&[self.name, "\n"][..], self.source]
            .concat()
            .concat()
            .into_bytes()
    }

    /// The digest of its code.
    pub fn digest(&self) -> [u8; 32] {
        sha256(&self.image())
    }

    /// Its contract for `need`: what `build` calls.
    ///
    /// # Errors
    /// Words that are no instance of their operator, and what [`contract`] refuses.
    pub fn built(&self, need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
        let covered = need.ops.iter().zip(self.covers).map(|(o, c)| {
            let (takes, gives) = (c.sizes)(&need.op_spec(o)?.attributes)?;
            Some(Covered {
                lies: c.lies,
                takes,
                gives,
            })
        });
        contract(
            need,
            self.digest(),
            &covered
                .collect::<Option<Vec<_>>>()
                .ok_or("an operator's words are no instance")?,
        )
    }
}

/// `all` and `kernels`, whose ids begin with `of`, for plans of the sizes `classes`.
pub fn catalog_with(
    mut all: KernelCatalogWire,
    of: &str,
    kernels: &[Kernel],
    classes: &[BatchBucketWire],
) -> KernelCatalogWire {
    all.entries.extend(kernels.iter().map(|k| KernelEntryWire {
        id: format!("{of}/{}", k.name),
        covers: CoversWire {
            target: coral_cpu_kernels::TARGET.to_string(),
            ops: k.covers.iter().map(Takes::pattern).collect(),
            buckets: vec![],
            items: vec![ItemFormWire::Row],
            parts: vec![PartPatternWire::Whole],
            followed_by: None,
        },
        build: KernelBuild::Whole(k.build),
    }));
    all.images.extend(kernels.iter().map(|k| CodeImageWire {
        digest: k.digest(),
        bytes: k.image(),
    }));
    for e in &mut all.entries {
        e.covers.buckets = classes.to_vec();
    }
    all.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: classes.to_vec(),
    }];
    all
}
