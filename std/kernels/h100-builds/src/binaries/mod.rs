//! Generated from the manifests: each binary's parameters, structs, block and build constants.
//! Never
//! edited by hand: `contract-scaffold sync` writes it.
use coral_plan_schema::binary::{
    BinaryField, BinaryParam, BinaryParamKind, BinaryStruct, BinaryTensorElem, BinaryTensorMap,
};

pub mod code;
pub mod coll;
pub mod matmul;
pub mod matmul_v4;

const fn p(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

const fn by(multiple_of: u64, p: BinaryParam) -> BinaryParam {
    BinaryParam { multiple_of, ..p }
}

const fn f(
    name: &'static str,
    kind: BinaryParamKind,
    param: u32,
    at: u32,
    bytes: u32,
) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: Some(BinaryField { param, at, bytes }),
        range32: false,
        multiple_of: 1,
    }
}

const fn n(p: BinaryParam) -> BinaryParam {
    BinaryParam { range32: true, ..p }
}

const fn r(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: true,
        multiple_of: 1,
    }
}

const fn s(
    param: u32,
    name: &'static str,
    bytes: u32,
    gaps: &'static [(u32, u32)],
) -> BinaryStruct {
    BinaryStruct {
        param,
        name,
        bytes,
        gaps,
    }
}

const fn m(elem: BinaryTensorElem, sizes: &'static [usize]) -> BinaryTensorMap {
    BinaryTensorMap { elem, sizes }
}
