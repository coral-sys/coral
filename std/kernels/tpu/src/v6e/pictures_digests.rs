//! The launch digest of each program of Gemma's pictures's form for v6e: the SHA-256 of its
//! StableHLO text, or of `no text yet: ` and its name for one that no plan launches by itself.
//!
//! Not typed by hand: `std/devices/tpu-vendor/make_wires.py` writes it.

/// (program, digest in lowercase hex), sorted by program.
#[rustfmt::skip]
pub const LAUNCH_DIGESTS: &[(&str, &str)] = &[
    ("all8_attend_group_h4_g2_d128_c128_s168_r1024_q64_bf16", "01791372758da497b1eed1dc6d2796436c24e1bfcddbe36df2dc6348424ae977"),
    ("all8_attend_group_h4_g2_d128_c128_s168_r512_q64_bf16", "a615ace97bec25a7c77806d1fdd4c6db098831ae7e3df4c216857b110098352b"),
    ("all8_attend_group_slid_h4_g2_d128_c128_w1024_s168_r1024_q64_bf16", "fb37764e54f951816d949e8abd85a17b92b0fbc30a7a45a4e1bdeea4051c9954"),
    ("all8_attend_group_slid_h4_g2_d128_c128_w1024_s168_r512_q64_bf16", "cd83908ecb2da0213a43daef82beef4013c7cc50543c6ef1e913309f83562883"),
    ("all8_attend_scaled_h4_g2_d128_c128_s168_p6144_r1024_q64_bf16", "2ce99a14cb6ad660cf5f3ff3548b6cc568201b74995c347760c5c4178428c6f5"),
    ("all8_attend_scaled_h4_g2_d128_c128_s168_p6144_r128_q64_bf16", "9b7a2c9728771b202a207dc07d4564e1af52da9cb14353a480f2bbe0e217f280"),
    ("all8_attend_scaled_h4_g2_d128_c128_s168_p6144_r256_q64_bf16", "301915b5085bdbeb50a0588347f8eefdc3e5f2d283f997e9103d5cee13ada6cc"),
    ("all8_attend_scaled_h4_g2_d128_c128_s168_p6144_r32_q32_bf16", "fdba17e4d488145639acb5d964d47c909f7f864a0652158db8140dbb8b625fcc"),
    ("all8_attend_scaled_h4_g2_d128_c128_s168_p6144_r512_q64_bf16", "19f1d2e31eeacbb64f8b9083fc9795a3ca65ce9bfda367d6088b2196421b41a2"),
    ("all8_attend_scaled_h4_g2_d128_c128_s168_p6144_r64_q64_bf16", "8b9fd73bdbeac8b94ff035780438f8938535d2061987d8cfa6c969667dbef1e0"),
    ("all8_embed_auxiliary_v262208_w5376_n147_d2_a256_r1024_bf16", "535177299febdc27ed34d8dd15c681e45b12ea518124f68a01de78b8d6e0e251"),
    ("all8_embed_auxiliary_v262208_w5376_n147_d2_a256_r512_bf16", "e30ab7f2afa5e18fa8317b4cefdc207e97072af2ba496a1cf713bd91dd6f791d"),
    ("all8_embed_none_auxiliary_v262208_w5376_n147_d2_r1024_bf16", "a3738dd867c57feaad760754f93506364c4f9e7801b905de9da74b1c8f80249b"),
    ("all8_embed_none_auxiliary_v262208_w5376_n147_d2_r128_bf16", "5818f58eec66817c772deb2348be7bcc9bc057f60ec1a0b4bf3e01853d732f49"),
    ("all8_embed_none_auxiliary_v262208_w5376_n147_d2_r256_bf16", "ef20f8e394f3ea79920a9103607a6d64f02e1f06827f00b9d6327a73ffe6879f"),
    ("all8_embed_none_auxiliary_v262208_w5376_n147_d2_r32_bf16", "89f3cf4213cc2245252f787dec9fd909abe4555e0f74bcc1f92827e1a6e961ad"),
    ("all8_embed_none_auxiliary_v262208_w5376_n147_d2_r512_bf16", "8a693fe68617acc384b50377eda4a979bdf1fc502f6656c4f6956992053caba8"),
    ("all8_embed_none_auxiliary_v262208_w5376_n147_d2_r64_bf16", "d9c09210a70e240fd197cf9dc74dfc8d8a4a08f4fce5cc5c5498a94f0b2dbe3c"),
    ("all8_heads_greedy_unfed_k5376_n32776_r32_bf16", "0dd01309c5bf45d443265960bc7bc1d629f4a33c282b75293a11273192a419dc"),
    ("all8_heads_greedy_unfed_k5376_n32776_r64_bf16", "0affb69a1c42ebfc15eac1823b643a3f8929b2248012be1c284a90764a09513a"),
    ("all8_keep_g2_d128_c128_p6144_r1024_bf16", "b8b8c4dcc7c701a206c3de71b1869a9704b85a08218676b7244b3fe2b1224cd5"),
    ("all8_keep_g2_d128_c128_p6144_r128_bf16", "d8442a4ac68bc6d780e239a55cbc17d9951e9e0f15a33caf52ce052f762a5503"),
    ("all8_keep_g2_d128_c128_p6144_r256_bf16", "9c58c6d6c8da0aec17ffbce5c014275a6855f5e72cb153b420f7363b912bbafc"),
    ("all8_keep_g2_d128_c128_p6144_r32_bf16", "ff3aa93b72e16748f891942699705c8ea750540cffee2e39e62c4abf79676b10"),
    ("all8_keep_g2_d128_c128_p6144_r512_bf16", "5e3a832b81bc25f98a1644b76667fbb89670f5832f228ad4ceae4710cd3cf029"),
    ("all8_keep_g2_d128_c128_p6144_r64_bf16", "e6ed4a97239cb28df59ccb48c472c89f8be87539270532474ac5297c96866a69"),
    ("all8_picked_heads_greedy_unfed_k5376_n32776_of1024_r64_bf16", "e1c3732a08b4b8eaa7fca06d2cd58a51fa00bd664988ec5ed00c7d5b7b25623a"),
    ("all8_picked_heads_greedy_unfed_k5376_n32776_of128_r64_bf16", "8298840ddbc2898fdad61f1aff469adef8de78ff9510af4f169a108d981e8f02"),
    ("all8_picked_heads_greedy_unfed_k5376_n32776_of256_r64_bf16", "41411771bb881039211c6f645234caf675175830cfdb3d177e5c01e944a5646b"),
    ("all8_picked_heads_greedy_unfed_k5376_n32776_of512_r64_bf16", "474ae8f154672f8c9353ef63b893aa3ddf376dcb69eda6c8b51b1c9972ef2089"),
    ("all8_picked_heads_sampled_k5376_n32776_of1024_r64_bf16", "176c60cfa77ad9a31e6a8ef395dca3df98adec1395575a5da3b7f99b28c20f67"),
    ("all8_picked_heads_sampled_k5376_n32776_of128_r64_bf16", "a67c3c6b98c2a242fa49e6b11b7e8d7a5fcd08f66d4c4cc3e79a04e808f6525e"),
    ("all8_picked_heads_sampled_k5376_n32776_of256_r64_bf16", "edbe243ce735b598a5765bb6aca1c158a038d982aee374bdc74bb715349fc2e1"),
    ("all8_picked_heads_sampled_k5376_n32776_of512_r64_bf16", "80e710af5cbcda2a7ee0c4a5c758321b53ab6171dc88aff2efbf6dd33ae68917"),
];
