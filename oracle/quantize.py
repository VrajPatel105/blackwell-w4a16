# quantize the weights first..
import torch

def quantize(W, group_size = 128):

    # W has shape [K, N]

    K = W.shape[0]
    N = W.shape[1]
    assert K % group_size == 0, "K is not a multiple of group_size" 

    num_shape_for_scale = K // group_size

    codes = torch.full((K, N), int(-1), dtype=torch.int16) # output
    scales = torch.full((num_shape_for_scale,N), float("nan"), dtype=torch.float16)

    # main loop

    for col in range(0, N): 

        for row in range(0, num_shape_for_scale):

            start = row * group_size

            group = W[start: start + group_size, col].float()

            scale = group.abs().amax() / 8

            if scale == 0:
                scale = 1.0

            q = torch.round(group / scale) + 8

            code = torch.clamp(q, min=0, max=15)

            codes[start: start + group_size, col] = code
            scales[row][col] = scale

    assert not (codes == -1).any(), "some codes were never filled"
    assert not torch.isnan(scales).any(), "some scales were never filled"

    return codes, scales
    