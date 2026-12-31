Holds no header. The vendored `src/vllm034/csrc/gdn/fused_gdn_decode_kernel.cu` includes `"../torch_utils.h"`; with
this directory on the include path, that name resolves to the build shim `../torch_utils.h` here.
