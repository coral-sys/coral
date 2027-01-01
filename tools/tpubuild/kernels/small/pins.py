from kernels.small import scaled_sum
from tpubuild.lower import Kernel, exact


def kernels() -> list[Kernel]:
    return [Kernel("scaled_sum", "scaled_sum_128x256_f32_v5e", "v5e", scaled_sum.kernel, scaled_sum.shapes(), {"factor": exact(scaled_sum.FACTOR)})]
