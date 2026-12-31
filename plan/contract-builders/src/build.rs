//! The builds of kernels, out of the table that `coral_plan_schema::binary` reads their manifests'
//! facts from. Plain Rust: each function hands over what stands there.
use crate::contract::{LaunchBuild, Builder, BuildParam, ParamTakes};
use crate::fields::FieldAt;
use crate::table::{BuildTable, MapElem};
use coral_plan_schema::binary::{
    codec_place, told_barrier, Binary, BinaryCall, BinaryParam, BinaryParamKind, BinaryStruct,
    BinaryTensorElem,
};

/// What `b` was compiled with.
fn table(b: &Binary) -> BuildTable {
    BuildTable {
        consts: b.consts,
        tune: b.tune,
        texts: b.texts,
        picks: b.picks,
    }
}

/// The element of a tensor map.
#[must_use]
pub const fn elem(e: BinaryTensorElem) -> MapElem {
    match e {
        BinaryTensorElem::U8 => MapElem::U8,
        BinaryTensorElem::U64 => MapElem::U64,
        BinaryTensorElem::F16 => MapElem::F16,
        BinaryTensorElem::Bf16 => MapElem::Bf16,
        BinaryTensorElem::F32 => MapElem::F32,
        BinaryTensorElem::I32 => MapElem::I32,
        BinaryTensorElem::U32 => MapElem::U32,
        BinaryTensorElem::I64 => MapElem::I64,
        BinaryTensorElem::Tf32 => MapElem::Tf32,
    }
}

/// [`elem`] the other way.
pub(crate) fn back(e: MapElem) -> BinaryTensorElem {
    match e {
        MapElem::U8 => BinaryTensorElem::U8,
        MapElem::U64 => BinaryTensorElem::U64,
        MapElem::F16 => BinaryTensorElem::F16,
        MapElem::Bf16 => BinaryTensorElem::Bf16,
        MapElem::F32 => BinaryTensorElem::F32,
        MapElem::I32 => BinaryTensorElem::I32,
        MapElem::U32 => BinaryTensorElem::U32,
        MapElem::I64 => BinaryTensorElem::I64,
        MapElem::Tf32 => BinaryTensorElem::Tf32,
    }
}

/// The parameter `p`.
fn param(p: &BinaryParam) -> BuildParam {
    let number = |width, most| ParamTakes::Number { width, most };
    BuildParam {
        name: p.name,
        multiple_of: p.multiple_of,
        range32: p.range32,
        field: p.field.map(|f| FieldAt {
            param: f.param,
            at: f.at,
        }),
        takes: match p.kind {
            BinaryParamKind::Ptr => ParamTakes::Pointer(None),
            BinaryParamKind::PtrTo(f) => ParamTakes::Pointer(Some(codec_place(f))),
            BinaryParamKind::NullPtr => ParamTakes::Null,
            BinaryParamKind::I32 => number(4, i64::from(i32::MAX)),
            BinaryParamKind::U32 => number(4, i64::from(u32::MAX)),
            BinaryParamKind::I64 | BinaryParamKind::U64 => number(8, i64::MAX),
            BinaryParamKind::F32Bits | BinaryParamKind::Bool => ParamTakes::Bits(4),
            BinaryParamKind::F64Bits => ParamTakes::Bits(8),
            BinaryParamKind::TensorMap(m) => ParamTakes::Map(elem(m.elem), m.sizes),
            BinaryParamKind::Opaque { .. } => ParamTakes::Other,
        },
    }
}

/// What a row of a contract names under the name of a build: one, or a list of which the rows of a
/// launch pick one.
#[derive(Clone, Copy)]
pub enum Builds {
    /// `X`.
    One(&'static Binary),
    /// `each LIST`.
    Each(&'static [&'static Binary]),
}

/// Whether the kernel reads no byte of the struct `s`: it is gaps alone.
fn never_read(s: &BinaryStruct) -> bool {
    s.gaps
        .iter()
        .map(|(_, bytes)| u64::from(*bytes))
        .sum::<u64>()
        == u64::from(s.bytes)
}

/// The build `b`.
#[must_use]
pub fn build(b: &Binary) -> LaunchBuild {
    let [x, y, z] = b.block;
    LaunchBuild {
        entry: b.entry,
        block: matches!(b.call, BinaryCall::Code).then_some((x, y, z)),
        params: b.params.iter().map(param).collect(),
        unread: b
            .structs
            .iter()
            .filter(|s| never_read(s))
            .map(|s| s.param)
            .collect(),
        masks: !b.masks.is_empty(),
        together: matches!(b.call, BinaryCall::Collective(_)),
        waits: matches!(b.call, BinaryCall::Collective(c) if matches!(told_barrier(c), Ok(true))),
        table: table(b),
        chosen: false,
    }
}

/// The build that a row names, if it names one: a contract whose rows name lists says
/// `x: Each<ROWS>` in its header.
#[must_use]
pub fn one(b: &mut Builder, of: Builds) -> LaunchBuild {
    match of {
        Builds::One(of) => build(of),
        Builds::Each(_) => {
            b.refuse("the row names a list of builds, and the header does not say what picks one: `x: Each<ROWS>`");
            build(&NONE)
        }
    }
}

/// Refuses a row that is only looked at where no build of its list takes `rows` rows, as [`each`]
/// does when its text is said.
pub fn looked_for(b: &mut Builder, of: Builds, rows: usize) {
    if let Builds::Each(list) = of {
        let tables = list.iter().map(|b| table(b)).collect();
        b.pick(tables, rows);
    }
}

/// The build that a row names: of a list the first that takes `rows` rows.
#[must_use]
pub fn each(b: &mut Builder, of: Builds, rows: usize) -> LaunchBuild {
    let list = match of {
        Builds::One(of) => return build(of),
        Builds::Each(list) => list,
    };
    let tables = list.iter().map(|b| table(b)).collect();
    let nth = b.pick(tables, rows);
    let mut found = build(list.get(nth).unwrap_or(&&NONE));
    found.chosen = true;
    found
}

/// What stands in the place of a build where none takes the rows. The builder has refused the
/// contract by then.
const NONE: Binary = Binary {
    entry: "",
    call: BinaryCall::Code,
    block: [1, 1, 1],
    consts: &[],
    tune: &[],
    texts: &[],
    picks: &[],
    masks: &[],
    params: &[],
    structs: &[],
};

#[cfg(test)]
#[path = "build_tests.rs"]
mod tests;
