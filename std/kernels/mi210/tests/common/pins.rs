//! The one list of pins: for each entry of the catalog at width 4,096 the SHA-256 over everything
//! it answers ([`super::pinned`]), at every step of the entry. A pin changes only with the contract
//! of its kernel, with the steps where it is served or with the plan data's own types, and then the
//! pull request shows both texts.
//!
//! A pin says that an answer is unchanged, not that it is right: that is for the tests against
//! recorded launches, manifests and sources.
use super::pinned::Entry;

/// The row kernels and the joins of two GPUs.
#[rustfmt::skip]
pub const ROWS: [Entry; 21] = [
    Entry { id: "ind_86034d73", ops: &[(&[38, 39], 4096)], pin: "a7340d2a06bb641a6c02e35fa3961af7a37eb483a93ff9785a944ce481369f99" },
    Entry { id: "ind_86034d73.copy", ops: &[(&[38, 39], 4096)], pin: "6db4172d5a7577ad441e307381ec71f6657c5d5875a35689c479d61019071381" },
    Entry { id: "ind_5727e995", ops: &[(&[38, 39], 4096), (&[0, 40], 4096)], pin: "5dc11dbb2e7e287af3c48482b8edd81a7ed22d57878b22a2932f4ba52972f216" },
    Entry { id: "ind_5727e995.copy", ops: &[(&[38, 39], 4096), (&[0, 40], 4096)], pin: "8e7ae4720d4a1ae1713e312bfe426117cb76b1b57b04cf103c3a328032bc2340" },
    Entry { id: "ind_267af156", ops: &[(&[38, 39], 14336)], pin: "6f40fe627a8cc769dd9a8ee8164713418f8ed0b920f3e3432e76b38c0696a355" },
    Entry { id: "ind_da55bf16", ops: &[(&[38, 39], 7168)], pin: "9d4e4aa3a0692f9f8b4ac4b0e444472a3364e88b4b315750da9605bb558061b9" },
    Entry { id: "embed_gather_bf16", ops: &[(&[38, 39], 4096)], pin: "e877e8fd6f09f555ad0817bfde965d71b15f92ec2eaecd6f2cdb5dac2e32ec99" },
    Entry { id: "embed_gather_bf16.copy", ops: &[(&[38, 39], 4096)], pin: "f42e09982b67912ad0167ac8c0147d12a03c2c14c390338a79a5f874cc7d3929" },
    Entry { id: "rope_rows_gather_bf16", ops: &[(&[38, 39], 128), (&[0], 128), (&[0], 128)], pin: "27d5296e249d7cda519f4b58257e297b6ee440b73dc5f3f0bfcb78e705f067ed" },
    Entry { id: "rope_rows_gather_bf16.copy", ops: &[(&[38, 39], 128), (&[0], 128), (&[0], 128)], pin: "aae335cfc295c37c223c40fea2ec8f1f5ed370416f4c461fda2779efc0b43a24" },
    Entry { id: "head_rows_bf16", ops: &[(&[38, 39], 4096)], pin: "8621dc9f7480984e064e3c49e033afde35321b471b609a8caa93b58dd42c8431" },
    Entry { id: "head_rows_bf16.copy", ops: &[(&[38, 39], 4096)], pin: "bb95ab0b14fb964a061ea467a573ae8ddddbd9ce3dbbc7c539c03916ba5ce4cb" },
    Entry { id: "ind_2e3ec014", ops: &[(&[38, 39], 1)], pin: "58f2a6ab4fc85bbffb8c760a47522dcdd93cfab166fe5006aff1600723f43562" },
    Entry { id: "ind_2e3ec014.copy", ops: &[(&[38, 39], 1)], pin: "08ab308b5c5ac05d90bc979268cc7a4c77ddfd7050de375f806c28999dc06309" },
    Entry { id: "sample_bf16", ops: &[(&[37, 38, 39], 1)], pin: "317e156f01d967d4e890b47c561a16a35ebfc78861f5728386d8183176867d86" },
    Entry { id: "sample_bf16.rows", ops: &[(&[37, 38, 39], 1)], pin: "a1926f11322b7a7355b1961c0d54f0fa031678199810e3ade4a966ade954bfd4" },
    Entry { id: "rccl_tree_all_reduce_sum_h4096_bf16", ops: &[(&[101, 102], 4096)], pin: "3cda103f8fe2d804df124bf8571e2e0cd6a173abd9f84a1c658d9dd688e41234" },
    Entry { id: "rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128", ops: &[(&[101, 102], 128_256)], pin: "4c1a3297dd662aa682d5631cc1e414c1a8d0c011144be07279870825057c53bc" },
    Entry { id: "rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128.rows", ops: &[(&[101, 102], 128_256)], pin: "b9fdfe7222e83b9ee616c4674ca44450ba15781a531f0c3fa3140d4c2b516c88" },
    Entry { id: "rccl_tree_all_gather_w2_vh2_i32", ops: &[(&[100], 1)], pin: "9ab6cce6f941396eb80acd12556293d837a67b567b2089e126e79bdd8632a2c5" },
    Entry { id: "rccl_tree_all_gather_w2_vh2_i32.rows", ops: &[(&[100], 1)], pin: "970d00ddea4c64df154d4b7fdf5acba98ed38a8c5a7bcf2b924d42e3d3783356" },
];

/// The kernels over the pool and the rotary turn.
#[rustfmt::skip]
pub const PAGED: [Entry; 17] = [
    Entry { id: "ind_e15bcaed", ops: &[(&[30, 36, 37], 4096), (&[31, 36, 37], 1024)], pin: "2965ca368fe4521c482e0493c2a1585e6101a747588c5dc29cadc832cde0f4ff" },
    Entry { id: "ind_e0025047", ops: &[(&[30, 36, 37], 2048), (&[31, 36, 37], 512)], pin: "bb6ae6ab6ef1c179a096efc11d1c7b3a5b03ea29f05e62a5e55454b47f4bee77" },
    Entry { id: "kv_write_bf16_kvh8_d128_p16", ops: &[(&[31, 36, 37], 1024), (&[20, 21], 1024)], pin: "fc4f4a66087b230ffc061e67842b6a2eb15f5115670145945f95612881970c08" },
    Entry { id: "kv_write_bf16_kvh4_d128_p16", ops: &[(&[31, 36, 37], 512), (&[20, 21], 512)], pin: "47bdfe3bb13367242a1ce1995c6854a6253192f31a2d34d70459ef40d2044007" },
    Entry { id: "uattn_bf16_qh32_kvh8_d128_p16_r32", ops: &[(&[30, 31, 32], 4096)], pin: "3754922acb110a847713c706937bb2ebedbfbcd4ee12c6f39cb7754e9940f9c3" },
    Entry { id: "uattn_bf16_qh16_kvh4_d128_p16_r32", ops: &[(&[30, 31, 32], 2048)], pin: "08ae3afcea1e9219585723d90963ea2606fee9b272dd6d6c75e23fefe8b19c87" },
    Entry { id: "uattn_bf16_qh32_kvh8_d128_p16_r32_m128", ops: &[(&[30, 31, 32], 4096)], pin: "126fdd92be27934232871ec5b4bdff997f33b035c46c4457cb025ddd93fc9f5a" },
    Entry { id: "uattn_bf16_qh16_kvh4_d128_p16_r32_m128", ops: &[(&[30, 31, 32], 2048)], pin: "247cc2bcf9dd70a24b931aeb75510c67ed9cf0433794ad49cea1850613003c2e" },
    Entry { id: "prompts_parted", ops: &[(&[30, 31, 32], 2048)], pin: "336cc27e69f031faede8c39aecaf3c711b789e889c8be044cae374a6e29c5a79" },
    Entry { id: "vua_decode_bf16_qh32_g4_d128_p16_s32_r32", ops: &[(&[30, 31, 32], 4096)], pin: "888163a4cef3c9e876d99083fbd2ff979340435c7d93092217f664be7e41ab98" },
    Entry { id: "vua_decode_bf16_qh32_g4_d128_p16_s16_r32", ops: &[(&[30, 31, 32], 4096)], pin: "78fb4cda1e903d9848d13b47a68d5b959b357345e6b75f8f78ecdefb30d5060a" },
    Entry { id: "vua_decode_bf16_qh16_g4_d128_p16_s64_r32", ops: &[(&[30, 31, 32], 2048)], pin: "e56acb83a672affa0d3d66730cdc101f8a1f5513cfbfae35c4df054d295e2f09" },
    Entry { id: "vua_decode_bf16_qh16_g4_d128_p16_s32_r32", ops: &[(&[30, 31, 32], 2048)], pin: "b11317dece5adb30d73f5c9a7830479130da44bddeb8e4990028405bf64c76f9" },
    Entry { id: "vua_decode_bf16_qh16_g4_d128_p16_s16_r32", ops: &[(&[30, 31, 32], 2048)], pin: "9ccb13f3bcf88df48d4a6a5ae9ac46289cde6f0b91c2b66373fe7be628a27105" },
    Entry { id: "starts_parted", ops: &[(&[30, 31, 32], 2048)], pin: "0e32e6b6a08e8eee0fa36897435ec14db171a07f20a5dbfef57ca0ffc1b62856" },
    Entry { id: "pfx_fwd_bf16_qh32_kvh8_d128_p16", ops: &[(&[30, 31, 32], 4096)], pin: "9eeb648161ec9a4cb9e863088b0f798deabd63070fd7ab17c5bbc1a69f94f7ad" },
    Entry { id: "pfx_fwd_bf16_qh16_kvh4_d128_p16", ops: &[(&[30, 31, 32], 2048)], pin: "bb8da03a8a232e9e502c347675f0c84df898cbb1a98ce000b7e1e51582bc07e3" },
];

/// The matrix products.
#[rustfmt::skip]
pub const PRODUCTS: [Entry; 12] = [
    Entry { id: "lt_l31_tp1_qkv", ops: &[(&[30, 31], 4096), (&[30, 32], 1024), (&[30, 33], 1024)], pin: "ea2b9876489fe9b815b094426f637a9fd7275af673a6afd95724f33f10a0cb6a" },
    Entry { id: "lt_l31_tp1_o", ops: &[(&[30, 31], 4096)], pin: "c1b74b024e9b93019bd34ae277d93789a6b39f0b6a43eaed4118bb3f32f1bc94" },
    Entry { id: "lt_l31_tp1_gate_up", ops: &[(&[30, 31], 14336), (&[30, 32], 14336)], pin: "cab10009924c8b4ddb7df84499d70ccb8fb0e6a974aaa5e9e619a88462a8afbb" },
    Entry { id: "lt_l31_tp1_down", ops: &[(&[30, 31], 4096)], pin: "e10abf34ad9a92392fa1c84536b5f9c37fcb53ec19dce05d16ec21222c060aa7" },
    Entry { id: "lt_l31_tp1_head", ops: &[(&[30, 31], 128_256)], pin: "42aab8f1fd267693eda3e5eb5918b288b09094932c18e0c327dab0e8fdbda1dc" },
    Entry { id: "lt_l31_tp1_head_emitting", ops: &[(&[30, 31], 128_256)], pin: "0b1b7305364018a35705679729c36dbcacea79ce75011f20af0df34df919fc05" },
    Entry { id: "lt_l31_tp2_qkv", ops: &[(&[30, 31], 2048), (&[30, 32], 512), (&[30, 33], 512)], pin: "127581a4e2f77e20465ccfd9084a87ebd67385ce66a4bd2a02f4e11a826e7c57" },
    Entry { id: "lt_l31_tp2_o", ops: &[(&[30, 31], 4096)], pin: "f9d056f626d5fba0e840ed392da86e1a04a26da7dc37447207dde51bd351e6be" },
    Entry { id: "lt_l31_tp2_gate_up", ops: &[(&[30, 31], 7168), (&[30, 32], 7168)], pin: "ec066b12b5cdf85af5a31b528303732e9a779b2c1e1450a8e58fd1491cf5ac4f" },
    Entry { id: "lt_l31_tp2_down", ops: &[(&[30, 31], 4096)], pin: "304ffe76deba639eadda374adba880b69daf6a2c69f991ca017fa3480cd2c476" },
    Entry { id: "lt_l31_tp2_head", ops: &[(&[30, 31], 64_128)], pin: "0efaa8519237542083bc8ee8a451c576e607d9b1d7be358ff18699b25146f84b" },
    Entry { id: "lt_l31_tp2_head_emitting", ops: &[(&[30, 31], 64_128)], pin: "84351ee2cb9d412b23a78d5200b44bf94b0229b6543a15627178589df30b4030" },
];
