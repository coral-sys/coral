// Planted kernels for the pdl wait-first evidence check (coral_offline_litmus::sass::pdl).
// pdl_wait_first: the programmatic dependency wait before any global access (must hold).
// pdl_read_first: a global load before the wait (must be refused).
extern "C" __global__ void pdl_wait_first(const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  y[i] = x[i] * 2.0f;
}

extern "C" __global__ void pdl_read_first(const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = x[i];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  y[i] = v * 2.0f;
}
