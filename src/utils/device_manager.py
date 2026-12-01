
from omegaconf import DictConfig
import torch
import torch.nn.functional as F


def patch_adaptive_avg_pool1d_for_mps():
    """Let F.adaptive_avg_pool1d work on MPS when the input length is not divisible by the output length.

    The MPS kernel raises for that case (https://github.com/pytorch/pytorch/issues/96056). The token
    compressor of Jasper-Token-Compression hits it for nearly every text longer than its threshold.
    Such calls are run on the CPU and the result moved back; all other calls are unchanged.
    Safe to call more than once.
    """
    if getattr(F.adaptive_avg_pool1d, "_mps_patched", False):
        return
    original = F.adaptive_avg_pool1d

    def adaptive_avg_pool1d(input, output_size):
        size = output_size[0] if isinstance(output_size, (tuple, list)) else output_size
        if input.device.type == "mps" and size is not None and input.shape[-1] % size != 0:
            return original(input.cpu(), output_size).to(input.device)
        return original(input, output_size)

    adaptive_avg_pool1d._mps_patched = True
    F.adaptive_avg_pool1d = adaptive_avg_pool1d


def get_device():

    print(f'is cuda available: {torch.cuda.is_available()}')  # Should return True if CUDA is available
    device = 'cpu'
    if torch.cuda.is_available():
        device = 'cuda' 
    elif torch.backends.mps.is_available():
        device = "mps"

    return device