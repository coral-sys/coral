//! **The borders of a card's kernel families, against numbers that a person wrote**, for the test
//! of a kernel crate. A family says at which steps a kernel is right and at which it is taken;
//! [`moved`] asks each kernel at both sides of every border of the numbers, and names the ones that
//! answer otherwise.
use crate::family::{BatchBucketRange, KernelApplicability};
use crate::kernel::BatchBucketWire;

/// A kernel by its name: where it is right, as one or several ranges, and where it is taken of
/// those.
pub type ExpectedKernelRanges<'a> = (&'a str, &'a [BatchBucketRange], BatchBucketRange);

/// A family by its name in the source, its kernels, and what a person says of each, in their order.
pub type ExpectedFamilyRanges<'a> = (
    &'a str,
    &'a [KernelApplicability],
    &'a [ExpectedKernelRanges<'a>],
);

/// **What `said` and the families of the file `source` do not agree on**: a family of the file
/// without numbers, one that the file lacks, kernels of other names, and each kernel with the first
/// step size at which its rules answer otherwise than its numbers. Empty where all agree.
#[must_use]
pub fn moved(source: &str, said: &[ExpectedFamilyRanges<'_>]) -> Vec<String> {
    let named: Vec<&str> = source.lines().filter_map(declared).collect();
    let mut out: Vec<String> = named
        .iter()
        .filter(|n| !said.iter().any(|s| s.0 == **n))
        .map(|n| format!("{n}: no numbers"))
        .collect();
    for (family, kernels, numbers) in said {
        if !named.contains(family) {
            out.push(format!("{family}: not in the file"));
        }
        if !kernels
            .iter()
            .map(|k| k.name)
            .eq(numbers.iter().map(|n| n.0))
        {
            out.push(format!("{family}: its kernels have other names"));
        }
        for (kernel, (name, right, taken)) in kernels.iter().zip(*numbers) {
            let sides: Vec<u64> = right.iter().chain([taken]).flat_map(sides).collect();
            let mut sizes = sides.iter().flat_map(|rows| {
                sides.iter().map(|steps| BatchBucketWire {
                    requests: *rows,
                    tokens: *steps,
                })
            });
            let wrong = |of: &BatchBucketWire| {
                let is = right.iter().any(|r| r.holds(*of));
                kernel.is_supported(*of) != is
                    || kernel.is_eligible(*of) != (is && taken.holds(*of))
            };
            if let Some(of) = sizes.find(wrong) {
                out.push(format!(
                    "{family}, {name}: another answer at {} requests with {} rows",
                    of.requests, of.tokens
                ));
            }
        }
    }
    out
}

/// The numbers at both sides of each border of `rule`.
fn sides(rule: &BatchBucketRange) -> Vec<u64> {
    let ends = [rule.requests, rule.tokens];
    ends.iter()
        .flat_map(|(from, to)| [from.saturating_sub(1), *from, *to, to.saturating_add(1)])
        .collect()
}

/// The name of the family that the line `l` declares as a constant, by value or by reference.
fn declared(l: &str) -> Option<&str> {
    let (left, of) = l
        .split_once(':')
        .filter(|_| !l.trim_start().starts_with("//"))?;
    let mut words = left.split(' ').rev();
    let name = words.next()?;
    let family = of
        .trim_start_matches([' ', '&'])
        .starts_with("KernelFamily<");
    (family && words.next() == Some("const")).then_some(name)
}
