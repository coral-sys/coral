//! **The reads of the published Gemma 3 27B over eight ranks on one device**, member by member
//! ([`crate::window_cells`]): each rank has a pool of its own a layer, and all go by the same
//! tables. The plan is that of `mesh`, on the mesh's own contracts.
use crate::gemma_on_mesh::{model, plans_of};
use crate::window_cells::{laid, size};
use coral_gemma3_tpu::REQUESTS;

#[test]
fn window_published_sizes_over_eight_ranks() {
    let plans = plans_of(&model(), &[size(32, 32), size(REQUESTS, 512)]);
    let (n, refused) = laid("Gemma 3 27B, eight ranks", &plans);
    // Keys and values of 62 layers on eight ranks, in two sizes.
    assert_eq!((n, refused), (2 * 62 * 8 * 2, 0));
}
