"""Explicit adapter for the pinned SmolVLA padding key; legacy runs opt out."""


def adapt_action_padding(batch, enabled=False, raw=None):
    if not enabled or 'action' not in batch:
        return batch
    import torch
    mask=batch.get('action_is_pad')
    if mask is None and raw is not None:
        mask=raw.get('action_is_pad')
    action=batch['action']
    if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or tuple(mask.shape)!=tuple(action.shape[:2]):
        raise ValueError('Missing or malformed action padding mask [B,H]')
    mask=mask.to(action.device)
    previous=batch.get('actions_id_pad')
    if previous is not None and not torch.equal(previous.to(mask.device),mask):
        raise ValueError('Conflicting action padding masks')
    return dict(batch,actions_id_pad=mask)
