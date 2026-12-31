//! A print of a launch's plan data: its kernel, rank, device, digest, grid, block, peer, arguments
//! and communicator, folded with FNV-1a. The recorder keeps it for every packed launch and a test
//! computes it for every launch a plan lists, so a launch is matched to a plan's event by content.
//! Two record classes of one model run the same kernels and differ here (their grids and argument
//! offsets). A print is not equality: two launches that print alike are reported by the matcher as
//! fitting two plans, never as matched.
use crate::recording::NamedParts;
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData, VarData};
use std::collections::BTreeSet;

struct Fnv(u64);

impl Fnv {
    fn add(&mut self, x: u64) {
        for b in x.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn linear(&mut self, l: &LinearData) {
        self.add(l.constant as u64);
        for (c, v) in &l.terms {
            self.add(*c as u64);
            let (tag, n) = match v {
                VarData::Dim(d) => (0, *d),
                VarData::Param(p) => (1, p.0),
                VarData::ItemDiv(m) => (2, *m),
                VarData::ItemMod(m) => (3, *m),
            };
            self.add(tag);
            self.add(n);
        }
        for (d, p) in &l.stride_terms {
            self.add(*d);
            self.add(*p);
        }
    }

    fn affine(&mut self, a: &AffineData) {
        self.linear(&a.linear);
        for (c, w) in &a.words {
            self.add(*c as u64);
            self.add(w.buffer.0);
            self.linear(&w.index);
        }
    }
}

/// The print of `l`.
pub fn launch_print(l: &LaunchData) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    for x in [
        l.kernel,
        l.rank,
        l.device,
        l.peer.unwrap_or(u64::MAX),
        l.comm.unwrap_or(u64::MAX),
    ] {
        h.add(x);
    }
    l.digest.iter().for_each(|b| h.add(u64::from(*b)));
    for a in l.grid.iter().chain(&l.block) {
        h.affine(a);
    }
    for a in &l.args {
        match a {
            ArgData::Ptr { buffer, offset } => {
                h.add(1);
                h.add(buffer.0);
                h.affine(offset);
            }
            ArgData::Scalar { value, width } => {
                h.add(2);
                h.affine(value);
                h.add(*width);
            }
            ArgData::Null => h.add(3),
        }
    }
    h.0
}

/// What `launches` (a pack's on its own device) name of their record's frame: the buffers they
/// point into or read a word of, and the parameters.
pub fn names<'l>(launches: impl Iterator<Item = &'l LaunchData>) -> NamedParts {
    let (mut buffers, mut params) = (BTreeSet::new(), BTreeSet::new());
    let mut linear = |l: &LinearData| {
        params.extend(l.terms.iter().filter_map(|(_, v)| match v {
            VarData::Param(p) => Some(p.0),
            _ => None,
        }));
        params.extend(l.stride_terms.iter().map(|(_, p)| *p));
    };
    for l in launches {
        let args = l.args.iter().filter_map(|a| match a {
            ArgData::Ptr { buffer, offset } => {
                buffers.insert(buffer.0);
                Some(offset)
            }
            ArgData::Scalar { value, .. } => Some(value),
            ArgData::Null => None,
        });
        for a in l
            .grid
            .iter()
            .chain(&l.block)
            .chain(args.collect::<Vec<_>>())
        {
            linear(&a.linear);
            for (_, w) in &a.words {
                buffers.insert(w.buffer.0);
                linear(&w.index);
            }
        }
    }
    NamedParts {
        buffers: buffers.into_iter().collect(),
        params: params.into_iter().collect(),
    }
}
