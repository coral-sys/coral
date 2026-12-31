//! The entries of the mixing of DeepSeek-V4-Flash's copies on several GPUs: each GPU computes one
//! value whole, or its own rows of it. At which steps each runs, and how many GPUs share it, says
//! who asks (`engines/deepseek4/h100-kernels`).
//!
//! **A GPU's own rows have the build that the step's rows have**, and not the one of so few rows:
//! vLLM cuts the width into 16 parts up to 1,664 rows of a step and into 4 above, and the two round
//! otherwise. So 512 rows of a step of 2,048 are not the same lines as a step of 512.
use super::*;
use crate::contracts::paged::drafter;
use crate::contracts::products::fp8_many_rows;
use crate::contracts::rows::{embed as first, hyper, norm, quantize_mx};
use crate::places::PlaceAmong;

by_rows!(embed_alike, first::embed_alike, for p: PlaceAmong<'_>, 1, p, "embed_129280_4096");
by_rows!(copies_alike, hyper::hyper_copies, for p: PlaceAmong<'_>, 1, p, "hyper_copies");
by_rows!(in_alike, hyper::hyper_in, for p: PlaceAmong<'_>, 1, p, "hyper_in");
by_rows!(in_alike_by_parts, hyper::hyper_in_by_parts, for p: PlaceAmong<'_>, 2, p, "hyper_in_16_parts");
by_rows!(out_in_alike_few, hyper::hyper_out_in, for p: PlaceAmong<'_>, 2, p, "hyper_out_in_t2");
by_rows!(out_in_alike_many, hyper::hyper_out_in, for p: PlaceAmong<'_>, 3, p, "hyper_out_in_t6");
by_rows!(out_in_alike_by_parts, hyper::hyper_out_in_by_parts, for p: PlaceAmong<'_>, 2, p, "hyper_out_in_16_parts");
by_rows!(out_alike, hyper::hyper_out, for p: PlaceAmong<'_>, 1, p, "hyper_out");
by_rows!(last_alike, hyper::hyper_last, for p: PlaceAmong<'_>, 1, p, "hyper_last");

by_rows!(in_quarter_16, hyper::hyper_in_by_parts, for p: PlaceAmong<'_>, 0, p, "hyper_in_16_parts");
by_rows!(in_quarter_4, hyper::hyper_in_by_parts, for p: PlaceAmong<'_>, 1, p, "hyper_in_4_parts");
by_rows!(out_in_quarter_16, hyper::hyper_out_in_by_parts, for p: PlaceAmong<'_>, 0, p, "hyper_out_in_16_parts");
by_rows!(out_in_quarter_4, hyper::hyper_out_in_by_parts, for p: PlaceAmong<'_>, 1, p, "hyper_out_in_4_parts");
by_rows!(out_quarter, hyper::hyper_out, for p: PlaceAmong<'_>, 0, p, "hyper_out");
by_rows!(last_quarter, hyper::hyper_last, for p: PlaceAmong<'_>, 0, p, "hyper_last");

// What the drafter starts from: the means of three mixings' copies, rounded, their product and its
// norm. A quarter of a step has the step's own build of the product. In a step of few rows each GPU
// makes them from the one value of the copies, as every plan had them.
by_rows!(means_quarter, drafter::drafter_means, for p: PlaceAmong<'_>, 0, p, "drafter_means");
by_rows!(rounded_means_quarter, quantize_mx::quantize_mx_by_group, for p: PlaceAmong<'_>, 4, p, "quantize_mx_12288");
by_rows!(start_quarter_512, fp8_many_rows::fp8_many1, for p: PlaceAmong<'_>, 23, p, "fp8_drafter_in_512");
by_rows!(start_quarter, fp8_many_rows::fp8_many1, for p: PlaceAmong<'_>, 24, p, "fp8_drafter_in_1024");
by_rows!(start_norm_quarter, norm::norm_by_width, for p: PlaceAmong<'_>, 0, p, "norm_4096");
