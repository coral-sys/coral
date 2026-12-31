//! What kernels compute, written once for every device: each part is the value and the footprint of
//! one operation over buffers it names, and a device's contract binds a binary's parameters to
//! those buffers.
#![forbid(unsafe_code)]

pub mod attention;
pub mod attention_group;
pub mod bits;
pub mod cut_gate;
pub mod draft;
pub mod drafted;
pub mod entries;
pub mod expert_sums;
pub mod experts;
pub mod facts;
pub mod gate;
pub mod hyper;
pub mod index;
pub mod index_entry;
pub mod joint;
pub mod kept;
pub mod latent;
pub mod need;
pub mod paged;
pub mod picture;
pub mod product;
pub mod product_codes;
pub mod quant;
pub mod quant_mx;
pub mod recurrent;
pub mod row;
pub mod sampler;
pub mod table;
pub mod turned;
