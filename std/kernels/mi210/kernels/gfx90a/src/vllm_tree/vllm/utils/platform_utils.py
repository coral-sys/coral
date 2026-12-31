# Import shim (AOT build only, not vLLM source): `num_compute_units` is called only by host
# launcher code (layernorm_guard.py calc_rows_per_block), which the AOT build never runs. Calling it
# fails.
def num_compute_units(device_index=0):
    raise RuntimeError("host launcher code is not available in the AOT build")


# `get_device_name_as_file_name` is called only by fused_moe.py's host config lookup (the AOT spec
# passes every tile constexpr). Calling it fails.
def get_device_name_as_file_name():
    raise RuntimeError("host launcher code is not available in the AOT build")
