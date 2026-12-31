"""Build shim (this project's, not vLLM's): `kernel_launcher`, which wraps a kernel's `__call__`. vLLM's looks the compiled kernel up, or compiles it, and launches it. This one compiles it with vLLM's
own inputs and options (`warmup_inputs`, `--enable-tvm-ffi`, a fake stream; vllm/model_executor/warmup/jit_warmup_cutedsl_helper.py, `compile_cutedsl`) and launches nothing. One input goes by the launch: the heads' weights have the format that the launch gives them in, bf16 as vLLM has them, or f32."""
import cutlass.cute as cute
from quack.compile_utils import make_fake_tensor
from vllm.cute_utils import torch_to_cute_dtype

WEIGHTS = 3  # their place among vLLM's inputs


def kernel_launcher(call):
    def compiled(self, **tensors):
        compile_key, _ = call(self, **tensors)
        host = self.kernel(compile_key)

        class Entry:
            """vLLM's host function under the form that tools/kbuild's worker reads: an object whose `kernel` is called once for the one launch, with the launch's arguments by their names."""

            def kernel(self, positions, q, cos_sin_cache, weights, q_fp8, weights_out, scale):
                return None

            @cute.jit
            def __call__(self, positions, q, cos_sin_cache, weights, q_fp8, weights_out, scale, stream):
                self.kernel(positions, q, cos_sin_cache, weights, q_fp8, weights_out, scale)
                host(positions, q, cos_sin_cache, weights, q_fp8, weights_out, scale, stream)

        Entry.__name__ = type(self).__name__
        inputs = list(self.warmup_inputs(compile_key))
        given = torch_to_cute_dtype(tensors["weights"].dtype)
        if inputs[WEIGHTS].element_type != given:
            inputs[WEIGHTS] = make_fake_tensor(given, inputs[WEIGHTS].shape, divisibility=8)
        return cute.compile(Entry(), *inputs, cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi")

    return compiled
