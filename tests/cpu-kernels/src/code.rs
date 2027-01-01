//! What a launch's code digest stands for on this device: the source of the kernel, that is its own
//! file and the helper files it declares, one after another. The digests are written down here;
//! `tests/kernel_code.rs` computes them again and fails when a source changed and its digest did
//! not, and when a kernel uses a file it does not declare.

/// The code of one kernel.
pub struct Code {
    /// The kernel's name; its file is `src/<name>.rs`.
    pub name: &'static str,
    /// The helper files it uses, by module name, or by path from this folder where they are another
    /// crate's.
    pub helpers: &'static [&'static str],
    /// The SHA-256 digest of the sources, in lowercase hexadecimal.
    pub sha256: &'static str,
    /// The sources: the helpers in the order above, then the kernel.
    pub sources: &'static [&'static str],
}

impl Code {
    /// The digest as bytes. A digest that is not 64 hexadecimal digits gives zeros in place of the
    /// wrong ones; the test refuses it.
    pub fn digest(&self) -> [u8; 32] {
        let mut out = [0; 32];
        for (byte, pair) in out.iter_mut().zip(self.sha256.as_bytes().chunks_exact(2)) {
            let digit = |c: u8| char::from(c).to_digit(16).unwrap_or(0) as u8;
            *byte = digit(pair[0]) * 16 + digit(pair[1]);
        }
        out
    }

    /// The bytes the digest is of.
    pub fn image(&self) -> Vec<u8> {
        self.sources.concat().into_bytes()
    }
}

macro_rules! code {
    ($name:literal, [$($helper:literal),*], $sha256:literal) => {
        Code {
            name: $name,
            helpers: &[$($helper),*],
            sha256: $sha256,
            sources: &[$(include_str!(concat!($helper, ".rs")),)* include_str!(concat!($name, ".rs"))],
        }
    };
}

pub(super) const LOOKUP: Code = code!(
    "lookup",
    ["words"],
    "62d1f3e45dfe8c9f78e9109dc90bcde8c2e8da75c1a5828d47da44094608a04c"
);
pub(super) const FEED_TOKEN: Code = code!(
    "feed_token",
    ["words"],
    "62e366c1e74058d597596e388c234700d2962657059545cf92c0884a398e21c4"
);
pub(super) const MATMUL: Code = code!(
    "matmul",
    ["words"],
    "6d20deb32a11f03f3390f2c8352ab4ed4578624cebeb4a553ca1243737eae5e0"
);
pub(super) const RMS_NORM: Code = code!(
    "rms_norm",
    ["words"],
    "c7ef72b83e024638f923f69fbe869c1a02f9a17bbe6946630d0c9dbfe2eba6f3"
);
pub(super) const ADD: Code = code!(
    "add",
    ["words"],
    "e0044a6b32ccd3c5d4faf750f7ba87882eede84c54f24f85e28e30c1a2dc0e5d"
);
pub(super) const GATED_SILU: Code = code!(
    "gated_silu",
    ["words"],
    "000f642bbbc1f17e7ecfc0f1e14c10a1a3842da79eec8ee0b60b46e05178e270"
);
pub(super) const GATED_GELU: Code = code!(
    "gated_gelu",
    ["words"],
    "9a3ff2232bb5a1ad95c48475b8abe73f02719f930dc37790d52d5369915cbf0f"
);
pub(super) const REPEAT_SLICE: Code = code!(
    "repeat_slice",
    ["words"],
    "6b7f8882cf506abbb49d628f239c4412a9910e966af0ea3accf25d947155d276"
);
pub(super) const ROTATE: Code = code!(
    "rotate",
    ["words"],
    "ff66d0920fe553376ed3394978ffa47dfb8951abe61337067d89e156a4312395"
);
pub(super) const ROTATE_PAIRS: Code = code!(
    "rotate_pairs",
    ["words"],
    "3d014e5e3f398472079787bea1e6b93bb5e6752094ac68276118f601a4c5641d"
);
pub(super) const TURN: Code = code!(
    "turn",
    ["words"],
    "f932aa97bf3807c4a408b3c6ced5337e7062a652cfa9a9b540b11e73f4d4dd2c"
);
pub(super) const SLICE: Code = code!(
    "slice",
    ["words"],
    "ee4e62924c2c20e8b15bf63de2fd2c9763566d94f43d4d256466f7c5554efb67"
);
pub(super) const CONCAT: Code = code!(
    "concat",
    ["words"],
    "89f1f8b9017faa60ae478350f7ad9d110cb3b88c5c5cbb12b6da10a158631361"
);
pub(super) const PAGED_ATTENTION: Code = code!(
    "paged_attention",
    ["words", "heads", "pages"],
    "e284c4e76f9bcabf7f0591e8211a57aa7c7d268ab9aa05028de285f39825e443"
);
pub(super) const FIRST_ATTENTION: Code = code!(
    "first_attention",
    ["words", "heads", "pages"],
    "fe835aad1367ae4eb86279d842b40542378e482153188400961c5cf95297bd23"
);
pub(super) const APART_ATTENTION: Code = code!(
    "apart_attention",
    ["words", "heads", "pages"],
    "09bedfa93228aa09f8cd84922ff7b6b4cd6f035e4b5416bf2b681b0c5726deac"
);
pub(super) const LATENT_ATTENTION: Code = code!(
    "latent_attention",
    ["words", "heads", "pages"],
    "4db560ae86066f72ab1f89f48ad1b7eb2f56ed7dc053790511de3937ec22f928"
);
pub(super) const KEEP_ROWS: Code = code!(
    "keep_rows",
    ["words"],
    "872c4c12c8f6bc7c56f9c4445ed2c361c813d496747ff21ae994c6553abb8c11"
);
pub(super) const SAMPLE: Code = code!(
    "sample",
    ["words"],
    "f257c3bc7fb33de4ca051266d5672775c32f968c66493c306408e776d3fd396a"
);
pub(super) const SCALE: Code = code!(
    "scale",
    ["words"],
    "594b2fa1a4f9421e970b24a63bf446fae3c1cdaf0378759a2a3ad33657c4ecff"
);
pub(super) const GATHER_ROWS: Code = code!(
    "gather_rows",
    ["words"],
    "6d7d91870d4db9a96974be3958a795c3d1306a06cf4ad96b9decb48ebc994328"
);
pub(super) const FULL_ATTENTION: Code = code!(
    "full_attention",
    ["words", "heads"],
    "693f07c12dfa2c808b3d17bbb082b9d4a4ff4a55e69c10293fe7c96b9281e9aa"
);
pub(super) const BLOCK_IDS: Code = code!(
    "block_ids",
    ["words", "ints"],
    "18a3533c5d2f4659529af8523fcdc6ddf875f6fbe7c3e3ef042179f13457d667"
);
pub(super) const BLOCK_PLACES: Code = code!(
    "block_places",
    ["words", "ints"],
    "46a89d0a1aa1d76c7231045825e16818eedb8844a2961aefdc0b3d7f35b09087"
);
pub(super) const BLOCK_MARKS: Code = code!(
    "block_marks",
    ["words"],
    "34efc6dca41834db0b7acaca3fe0d5e4f490891b030721e6e7d4acc56f3f5a0e"
);
pub(super) const UNMASK: Code = code!(
    "unmask",
    ["words", "ints"],
    "6c46fad49b0a513d0faaeedf9037191dcc33481e638982e436553dcc8d06b846"
);
pub(super) const GATED_DELTA: Code = code!(
    "gated_delta",
    ["words"],
    "32b32b74d1bd16df59db076b6f0c76eaf365c9f3090ed33d3a2892bb0c7bc472"
);
pub(super) const GATED_DELTA_RUNS: Code = code!(
    "gated_delta_runs",
    ["words", "gated_delta", "runs"],
    "c8e9097ccb7ae88fac95bccdbf4369dee60c3db39d96cc8bf90f4e05c88fc47b"
);
pub(super) const SHORT_CONV: Code = code!(
    "short_conv",
    ["words"],
    "23e80834adaeb8ebc9beadb7bf9a3b2b515c2d4e2b6b85f9d357e40ba1c2a36b"
);
pub(super) const SHORT_CONV_RUNS: Code = code!(
    "short_conv_runs",
    ["words", "short_conv", "runs"],
    "7cb597c8dabf30ce41b7d6615d6d964c555bf70dece093c9c4adeae17a557aba"
);
pub(super) const GATED_SIGMOID: Code = code!(
    "gated_sigmoid",
    ["words"],
    "c3ebf320f0dc4f2ab5341f47916928df58202c39a2afbbb89f91406a2e6f1ab2"
);
pub(super) const EXPERT_CHOICE: Code = code!(
    "expert_choice",
    ["words", "ints"],
    "636807f4b9c107b0b700b74bae18d72c48fd2fa6b2f0c9e809ebec11688bfcd6"
);
pub(super) const EXPERT_WEIGHTS: Code = code!(
    "expert_weights",
    ["words"],
    "d4ea94ec76e425b750475eaffa128177ebdc599710e7bd3134a1ffc8457dcc8f"
);
pub(super) const EXPERT_PRODUCT: Code = code!(
    "expert_product",
    ["words"],
    "776586bbd56ff9c7cd7570c0b54d43303409c890f67e67415c26594880972df1"
);
pub(super) const EXPERT_SUM: Code = code!(
    "expert_sum",
    ["words"],
    "02e14d663f0b64a5d3b513bd8ca83a12e3cbe7a0328d21cb9206a8efd297c0c4"
);
pub(super) const EXPERT_PAIRS: Code = code!(
    "expert_pairs",
    ["words"],
    "dabb2e1ab9812d58bd1cc56aff788c6425d09236d037b15894ec513236648741"
);
pub(super) const GATED_EXPERTS: Code = code!(
    "gated_experts",
    ["words"],
    "af1de55759973a6fefda277bc5015067e9c0e8bc6ea2c6e8552514d2b2ddd9ed"
);
pub(super) const BLOCK_ROWS: Code = code!(
    "block_rows",
    [
        "words",
        "../../../tools/operator-values/src/math",
        "../../../tools/operator-values/src/lib"
    ],
    "a193f4001961b2271d15de5a2c4acf4cbbcb933ca09f0cb739440dd4181dd6f8"
);
pub(super) const BLOCK_READS: Code = code!(
    "block_reads",
    [
        "words",
        "../../../tools/operator-values/src/math",
        "../../../tools/operator-values/src/lib",
        "pages"
    ],
    "b52eea7c626d6fe8ebefb499db9457621febabe521864a79847ac169cadb976c"
);
pub(super) const CLOSED_BLOCKS: Code = code!(
    "closed_blocks",
    ["words"],
    "83df0252da0a383f4e55da35e0c499cdce966963625c01787aabcae0d9d8efac"
);
pub(super) const KEEP_END: Code = code!(
    "keep_end",
    ["words"],
    "0481bdf0a9463c2eb702197be249d19ff7c6a38800bec4b3217943f94d3a8252"
);
pub(super) const KEEP_ROW: Code = code!(
    "keep_row",
    ["words"],
    "72974a31be3d78d760c5bde1bf975b371ed1a4e71b299c2f647d4ffe1c5cf2df"
);
pub(super) const BROUGHT_EMBED: Code = code!(
    "aux_inputs/embed",
    ["words"],
    "e098d965584d3582b4f669c7dbdd92d63bb5534c39612d2c223479018ddd75fc"
);
pub(super) const BROUGHT_ATTENTION: Code = code!(
    "aux_inputs/attention",
    ["heads", "words"],
    "b2c896fafdf4377d76cff0c5f71c8eebfe5f181ed35477f34a63388ee3ebc978"
);
pub(super) const BROUGHT_PATCHES: Code = code!(
    "aux_inputs/patches",
    ["words"],
    "90e10fbf5dc431d8cd2b23fda92144b095fcec301131063bf7203531cb40d533"
);
pub(super) const BROUGHT_PRODUCT: Code = code!(
    "aux_inputs/product",
    ["words"],
    "489f90492b007cfa7db3fbce2d6035e91c18e5c8f5b3b08af93f1b9870fa09c9"
);
pub(super) const BROUGHT_BIAS: Code = code!(
    "aux_inputs/bias",
    ["words"],
    "93672bfdd324d62926503ad76f3b30ab557b419fd38424e0124f77b6c893fdfb"
);
pub(super) const BROUGHT_LAYER_NORM: Code = code!(
    "aux_inputs/layer_norm",
    ["words"],
    "3509e53cec0496e7250cf953a3fc84e66694a7abeb886ac313f5e0ae1231f006"
);
pub(super) const BROUGHT_WHOLE_ATTENTION: Code = code!(
    "aux_inputs/whole_attention",
    ["heads", "words"],
    "8160ba33ddb12c54b705bbb0c637d9074654606068e37c51b7a321256eeeb471"
);
pub(super) const BROUGHT_MEAN: Code = code!(
    "aux_inputs/mean",
    ["words"],
    "c03e3d9bd70274c4318c43c2259e63486e0f02280510d0d17594230ed039325d"
);
pub(super) const LISTS_JOIN: Code = code!(
    "lists_join",
    ["words"],
    "26821d290accabe64be0e3d62dfe0bbdd175de04058da3a3d32b77b1a199e938"
);
pub(super) const LISTS_UNLIKE: Code = code!(
    "lists_unlike",
    ["words"],
    "3ce271aca66e241b1acf36ec2af2d298c3746536a080e90d428bdef0056cd7fc"
);
pub(super) const TWO_PRODUCTS: Code = code!(
    "two_products",
    ["words"],
    "d0e8e9fd6a041d0ea70c7f5c481d37b96ffe2e4e6669227e10ae949476b0892a"
);
