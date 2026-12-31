//! A pool of 3 pages of 64 bytes that two layers share, in two plans. Each layer has two rows of 8
//! bytes for its keys and two for its values in a page, and the second layer's buffer starts at
//! byte 32 of the first page.
use super::{check_pools, PoolRefused};
use crate::session::homes::FrameFault;
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::data::{
    AllocData, BufferData, DeploymentData, DeviceData, DeviceKindData, FrameData, LinearData,
    PlanData, PolicyData, VarData,
};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use coral_plan_dataflow::values_kv_x::KvPoolLayoutData;

fn tile(c: i64, k: i64) -> LinearData {
    let terms = if k == 0 {
        vec![]
    } else {
        vec![(k, VarData::Param(ParamIx(0)))]
    };
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

/// The layers' parts of the first page, then the other pages. Buffer 0 is the first layer's, 1 the
/// second's, 2 another allocation's.
fn frame(pages: (i64, i64)) -> FrameData {
    let on = |tiles| AllocData { device: 0, tiles };
    let buffer = |alloc, first, count| BufferData {
        alloc,
        first,
        count,
    };
    FrameData {
        params: vec![pages],
        allocs: vec![
            on(vec![tile(32, 0), tile(32, 0), tile(-64, 64)]),
            on(vec![tile(100, 0)]),
        ],
        buffers: vec![buffer(0, 0, 3), buffer(0, 1, 2), buffer(1, 0, 1)],
    }
}

fn deployment(frames: Vec<FrameData>) -> DeploymentData {
    let plan = |frame| PlanData {
        units: vec![],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![DeviceData {
            node: 0,
            kind: DeviceKindData::Device {
                backend: "cpu:test".into(),
            },
            ordinal: 0,
        }],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans: frames.into_iter().map(plan).collect(),
    }
}

/// The cache in buffer `b` whose rows start at byte `br` of a page.
fn cache(b: u64, br: i64) -> PagedCacheLayoutData {
    PagedCacheLayoutData {
        layout: KvPoolLayoutData {
            pool: BufferIx(b),
            cell_width_bytes: 4,
            page_bytes: 64,
            row_bytes: 8,
            elements_per_row: 2,
            first_row_offset: br,
        },
        rows_per_page: 2,
        places: 1,
    }
}

/// Both layers' keys and values, each with `units` pages.
fn four(units: u32) -> Vec<(PagedCacheLayoutData, u32)> {
    [(0, 0), (0, 16), (1, 0), (1, 16)]
        .map(|(b, br)| (cache(b, br), units))
        .into()
}

fn two_plans() -> DeploymentData {
    deployment(vec![frame((3, 3)), frame((3, 3))])
}

/// As many units as pages pass for every layer; the buffer of the second has less than 3 whole
/// pages from its start on.
#[test]
fn a_store_of_the_pools_pages_is_accepted() {
    assert_eq!(check_pools(&two_plans(), &four(3)), Ok(()));
    assert_eq!(check_pools(&two_plans(), &four(0)), Ok(()));
}

#[test]
fn a_store_of_one_unit_more_is_refused_for_every_cache() {
    for (c, bytes) in [192, 192, 160, 160].into_iter().enumerate() {
        let mut ps = four(3);
        ps[c].1 = 4;
        let no = PoolRefused::Short {
            plan: 0,
            cache: c,
            bytes,
            units: 4,
        };
        assert_eq!(check_pools(&two_plans(), &ps), Err(no));
    }
}

/// Every plan is compared, and one with a smaller pool is named.
#[test]
fn a_plan_with_a_smaller_pool_is_refused() {
    let d = deployment(vec![frame((3, 3)), frame((2, 2))]);
    assert_eq!(
        check_pools(&d, &four(3)),
        Err(PoolRefused::Short {
            plan: 1,
            cache: 0,
            bytes: 128,
            units: 3
        })
    );
}

#[test]
fn a_buffer_without_one_size_is_refused() {
    let refused = |f: FrameData, b, why| {
        let no = PoolRefused::Buffer {
            plan: 0,
            cache: 0,
            why,
        };
        assert_eq!(
            check_pools(&deployment(vec![f]), &[(cache(b, 0), 3)]),
            Err(no)
        );
    };
    // A record may choose the number of pages. The plan lacks the buffer. The buffer lacks a tile.
    refused(frame((3, 4)), 0, FrameFault::Varies(0));
    refused(frame((3, 3)), 3, FrameFault::Buffer(3));
    let mut lacks = frame((3, 3));
    lacks.buffers[0].count = 4;
    refused(lacks, 0, FrameFault::Buffer(0));
    // With 0 pages, the last tile would have a negative size.
    refused(frame((0, 0)), 0, FrameFault::Tile(0));
}

/// The rows of a page end inside it, a row starts inside it and holds its elements, and a page has
/// rows.
#[test]
fn rows_that_do_not_fit_a_page_are_refused() {
    let wrong: [fn(&mut PagedCacheLayoutData); 6] = [
        |c| c.layout.first_row_offset = 56,
        |c| c.layout.first_row_offset = -8,
        |c| c.layout.elements_per_row = 3,
        |c| c.layout.elements_per_row = -1,
        |c| c.rows_per_page = 0,
        |c| c.layout.row_bytes = i64::MAX,
    ];
    for (i, change) in wrong.into_iter().enumerate() {
        let mut c = cache(0, 16);
        change(&mut c);
        assert_eq!(
            check_pools(&two_plans(), &[(cache(0, 0), 3), (c, 3)]),
            Err(PoolRefused::Rows { cache: 1 }),
            "{i}"
        );
    }
}

/// Two values side by side in each row: rows of 32 bytes, 24 for the first value and 8 for the
/// second. The last row of the second value ends with the page, though a whole stride from its
/// start would not. Units up to the last page of the pool pass, one more is refused, and so is a
/// start one element further on.
#[test]
fn two_values_side_by_side_in_each_row_are_accepted() {
    let beside = |br, ne, units| {
        let mut c = cache(0, br);
        (c.layout.row_bytes, c.layout.elements_per_row) = (32, ne);
        (c, units)
    };
    assert_eq!(
        check_pools(&two_plans(), &[beside(0, 6, 3), beside(24, 2, 3)]),
        Ok(())
    );
    let short = PoolRefused::Short {
        plan: 0,
        cache: 1,
        bytes: 192,
        units: 4,
    };
    assert_eq!(
        check_pools(&two_plans(), &[beside(0, 6, 3), beside(24, 2, 4)]),
        Err(short)
    );
    assert_eq!(
        check_pools(&two_plans(), &[beside(0, 6, 3), beside(28, 2, 3)]),
        Err(PoolRefused::Rows { cache: 1 })
    );
}

/// Numbers at the ends of their types refuse, whatever the products are.
#[test]
fn numbers_too_large_are_refused() {
    let mut c = cache(0, 0);
    c.layout.page_bytes = i64::MAX;
    let no = PoolRefused::Short {
        plan: 0,
        cache: 0,
        bytes: 192,
        units: u32::MAX,
    };
    assert_eq!(check_pools(&two_plans(), &[(c, u32::MAX)]), Err(no));
    let mut c = cache(0, 0);
    (c.layout.elements_per_row, c.layout.cell_width_bytes) = (i64::MAX, u64::MAX);
    assert_eq!(
        check_pools(&two_plans(), &[(c, 3)]),
        Err(PoolRefused::Rows { cache: 0 })
    );
}
