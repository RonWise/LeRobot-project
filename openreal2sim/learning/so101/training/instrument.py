"""Scoped observers: do not replace the training objective or optimizer step."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from unittest.mock import patch
from .evidence import preserved_rng


@contextmanager
def diagnostic_context(policy):
    modes = [(m, m.training) for m in policy.modules()]
    queues = deepcopy(getattr(policy, '_queues', None))
    try:
        with preserved_rng():
            yield
    finally:
        for module, mode in modes:
            module.training = mode
        if queues is not None:
            policy._queues = queues


class CoreCapture:
    """Observe actual SmolVLA flow tensors, including noise sampled by upstream code."""
    def __init__(self, core, first_callback):
        self.core = core
        self.callback = first_callback
        self.first = True
        self.last = None
        self.shapes = {}

    def __enter__(self):
        self.original = self.core.forward
        self.patcher = patch.object(self.core, 'forward', self.forward)
        self.patcher.start()
        return self

    def __exit__(self, *exc):
        self.patcher.stop()

    def forward(self, *args, **kwargs):
        if not self.first:
            result = self.original(*args, **kwargs)
            self.last = result.detach()
            return result
        values = {}
        def shape(value):
            if hasattr(value, 'shape'): return list(value.shape)
            if isinstance(value, (tuple,list)): return [shape(v) for v in value]
            return None
        self.shapes = {k: shape(v) for k,v in zip(
            ['images','image_masks','language_tokens','language_masks','state_padded','actions_padded'],args)}
        def embedding(key,fn):
            def call(*a,**k):
                result=fn(*a,**k);self.shapes[key]=shape(result);return result
            return call
        def sampler(key, fn):
            def call(*a, **k):
                value = fn(*a, **k)
                values[key] = value.detach()
                return value
            return call
        def output_hook(module, inputs, output):
            values['predicted_velocity'] = output.detach()
        actions = args[5] if len(args) > 5 else kwargs['actions']
        for key, index in [('noise', 6), ('time', 7)]:
            explicit = args[index] if len(args) > index else kwargs.get(key)
            if explicit is not None:
                values[key] = explicit.detach()
        with ExitStack() as stack:
            for method in ('embed_prefix','embed_suffix'):
                if hasattr(self.core,method):
                    stack.enter_context(patch.object(self.core,method,embedding(method,getattr(self.core,method))))
            stack.enter_context(patch.object(self.core, 'sample_noise', sampler('noise', self.core.sample_noise)))
            stack.enter_context(patch.object(self.core, 'sample_time', sampler('time', self.core.sample_time)))
            handle = self.core.action_out_proj.register_forward_hook(output_hook)
            stack.callback(handle.remove)
            result = self.original(*args, **kwargs)
        a = actions.detach()
        t = values['time'][:, None, None]
        values.update(actions_padded=a, x_t=t*values['noise']+(1-t)*a,
                      target_velocity=values['noise']-a, squared_error=result.detach())
        self.callback({k: v[:1].float().cpu().numpy() for k, v in values.items()})
        self.first = False
        self.last = result.detach()
        return result
