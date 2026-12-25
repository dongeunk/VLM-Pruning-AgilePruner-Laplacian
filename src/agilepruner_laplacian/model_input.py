"""Compact an already-processed, unpadded TinyLLaVA prompt in patch order."""


def compact_ids(input_ids, attention, image_positions, packed_ids):
    import torch

    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or attention.shape != input_ids.shape:
        raise ValueError('Adapter expects one unpadded prompt')
    if not (attention == 1).all():
        raise ValueError('Adapter expects all prompt positions to be unpadded')
    n = len(image_positions)
    if packed_ids != sorted(set(packed_ids)) or any(i < 0 or i >= n for i in packed_ids):
        raise ValueError('Invalid original packed row order')
    take = torch.ones(input_ids.shape[-1], device=input_ids.device, dtype=torch.bool)
    take[image_positions] = False
    take[image_positions[packed_ids]] = True
    return input_ids[:, take], attention[:, take]
