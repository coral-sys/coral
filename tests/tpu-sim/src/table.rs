//! **What the tables of the small models share**: the step sizes, the form of a kernel, and what
//! each table is held to beside the served one (`against`, in its tests).
use coral_kernel_tpu::catalog::offer::TARGET;
use coral_plan_schema::declared::{CardKernel, DeclaredText};
use coral_plan_schema::kernel::BatchBucketWire;

/// The step sizes: a row of each of up to 8 requests, and up to 32 rows of answers and prompts.
pub const SIZES: &[BatchBucketWire] = &[
    BatchBucketWire {
        requests: 8,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 8,
        tokens: 32,
    },
];

pub(crate) const fn kernel(text: &'static DeclaredText, most: &'static [i64]) -> CardKernel {
    CardKernel {
        text,
        most,
        without: &[],
    }
}

pub(crate) type Row<T> = Result<T, &'static str>;

/// The device kind that a plan names.
pub const KIND: &str = TARGET;

/// The tables of the small models beside the served one.
#[cfg(test)]
pub(crate) mod against {
    use coral_kernel_tpu::{declared, launch_digests::LAUNCH_DIGESTS};
    use coral_plan_schema::binary::Binary;
    use coral_plan_schema::data::ArgWire;
    use coral_plan_schema::declared::{CardKernel, DeclaredWire};
    use std::collections::BTreeSet;

    /// **The served table has no program of `small`**: what a real start asks finds none of them.
    pub fn served_has_none(small: &[&[&Binary]]) {
        let names: BTreeSet<&str> = small.iter().flat_map(|l| *l).map(|b| b.entry).collect();
        let both = |of: &BTreeSet<&str>| LAUNCH_DIGESTS.iter().filter(|s| of.contains(s.0)).count();
        println!(
            "{} names beside {} served ones",
            names.len(),
            LAUNCH_DIGESTS.len()
        );
        assert!(
            !names.is_empty() && !LAUNCH_DIGESTS.is_empty(),
            "nothing was compared"
        );
        assert_eq!(both(&names), 0);
        // Planted: a small table with a program of the served one.
        assert_eq!(both(&BTreeSet::from([LAUNCH_DIGESTS[0].0])), 1);
    }

    /// What a program is launched with, without a size: each argument's name and use in the
    /// launch's order, the operators, and how many views the launch reads and writes.
    type Operands = (Vec<String>, Vec<&'static str>, [usize; 4]);

    fn operands(d: &DeclaredWire) -> Operands {
        let e = &d.contract.events[0];
        let args = e.launches[0].args.iter().map(|a| match a {
            ArgWire::Ptr { buffer, .. } => {
                let b = &d.buffers[buffer.0 as usize];
                format!("{} {:?}", b.name, b.usage)
            }
            other => format!("{other:?}"),
        });
        let facts = d.contract.inputs.len();
        let counts = [e.reads.len(), e.writes.len(), facts, d.buffers.len()];
        (args.collect(), d.ops.iter().map(|o| o.0).collect(), counts)
    }

    /// The rows of a contract that are asked: more than any has.
    const ASKED: u64 = 32;

    /// What `k` declares in each of its rows, where each count of rows or requests is one of `of`;
    /// a third count is the pool's pages: at their most, or half as many, since the programs of a
    /// model are made for one number. A row that is made for other sizes declares nothing.
    fn all_of(k: &CardKernel, of: &[i64]) -> Vec<DeclaredWire> {
        let mut sizes: Vec<Vec<i64>> = vec![vec![]];
        for (at, most) in k.most.iter().enumerate() {
            let pages = [*most, *most / 2];
            let tried = if at < 2 { of } else { &pages[..] };
            let longer = |s: &Vec<i64>| -> Vec<Vec<i64>> {
                tried.iter().map(|n| [&s[..], &[*n]].concat()).collect()
            };
            sizes = sizes.iter().flat_map(longer).collect();
        }
        let in_row = |row| sizes.iter().filter_map(move |s| (k.text.declared)(row, s));
        assert_eq!(in_row(ASKED).count(), 0, "{}: a row more", k.text.name);
        (0..ASKED).flat_map(in_row).collect()
    }

    /// **Each contract of `small` launches its program with the operands of the served one of its
    /// name, in the same order and for the same use**, at the step sizes `steps`. So two arguments
    /// that changed places in one of the two are seen; a mistake that is in both is not.
    pub fn operands_are_served<'a>(small: impl IntoIterator<Item = &'a CardKernel>, steps: &[i64]) {
        let small: Vec<&CardKernel> = small.into_iter().collect();
        let (mut seen, mut planted) = (0, 0);
        for k in &small {
            let mut all = declared::KERNELS.iter();
            let served = all
                .find(|s| s.text.name == k.text.name)
                .expect("a served one");
            let served: Vec<Operands> = all_of(served, &[32, 256, 512, 1024, 2048])
                .iter()
                .map(operands)
                .collect();
            let of = all_of(k, steps);
            assert!(
                !served.is_empty() && !of.is_empty(),
                "{}: nothing was compared",
                k.text.name
            );
            for mut d in of {
                assert!(
                    served.contains(&operands(&d)),
                    "{}: {:?} is none of {served:?}",
                    k.text.name,
                    operands(&d)
                );
                seen += 1;
                // Planted: the first two arguments in each other's place.
                d.contract.events[0].launches[0].args.swap(0, 1);
                assert!(
                    !served.contains(&operands(&d)),
                    "{}: arguments 0 and 1 may change places",
                    k.text.name
                );
                planted += 1;
            }
        }
        println!("{seen} launches of {} contracts as the served ones, {planted} with two arguments exchanged told", small.len());
        assert!(seen >= small.len() && planted == seen);
    }
}
