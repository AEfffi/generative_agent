import torch


def _parameter_like(value, reference):
    """Convert scalar/list statistics to the tensor's dtype and device.

    Lists with two or six entries then broadcast over the final coordinate or
    feature axis. This permits train-only per-channel statistics instead of a
    single scalar range shared by unrelated dimensions.
    """
    if torch.is_tensor(value):
        return value.to(device=reference.device, dtype=reference.dtype)
    return torch.as_tensor(value, device=reference.device, dtype=reference.dtype)


def normalize_min_max(t, min_val, max_val, a, b, identity=False):
    '''
    Normalize t to [a, b] range
    Args:
    t: input tensor
    min_val: minimum value of t
    max_val: maximum value of t
    a: minimum value of the output range
    b: maximum value of the output range
    '''
    if identity:
        return t
    else:
        min_val = _parameter_like(min_val, t)
        max_val = _parameter_like(max_val, t)
        value_range = max_val - min_val
        value_range = torch.where(
            value_range == 0, torch.ones_like(value_range), value_range
        )
        return (b - a) * (t - min_val) / value_range + a

def unnormalize_min_max(t, min_val, max_val, a, b, identity=False):
    '''
    Unnormalize t from [a, b] range back to [min_val, max_val] range
    Args:
    t: input tensor
    min_val: minimum value of t
    max_val: maximum value of t
    a: minimum value of the input range
    b: maximum value of the input range
    '''
    if identity:
        return t
    else:
        min_val = _parameter_like(min_val, t)
        max_val = _parameter_like(max_val, t)
        return (t - a) * (max_val - min_val) / (b - a) + min_val


def unnormalize_sqrt(traj_data, a, b):
    '''
    Unnormalize input tensor from [-1, 1] using square root.
    @param traj_data: [*, 2]
    @param a: [2]
    @param b: [2]
    '''
    traj_data = (traj_data - b.reshape(*([1] * (traj_data.dim() - 1)), -1)) * a.reshape(*([1] * (traj_data.dim() - 1)), -1)
    traj_data = torch.sign(traj_data) * traj_data ** 2
    return traj_data
