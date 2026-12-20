"""Full render-only replicas of the original scene with depth fog at the grid edge."""

from dataclasses import dataclass
from pathlib import Path
import math
from numbers import Real
import shutil
import tempfile

import sapien

from .presentation_grid import PresentationGrid, PresentationGridConfig, parse_presentation_grid_config


def _number(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'presentation_infinite.{name} must be finite numeric')
    if minimum is not None and value < minimum:
        raise ValueError(f'presentation_infinite.{name} must be >= {minimum}')
    return float(value)


def _vector(value, name, length, minimum=None):
    if not isinstance(value, (tuple, list)) or len(value) != length:
        raise ValueError(f'presentation_infinite.{name} must have {length} elements')
    return tuple(_number(x, name, minimum) for x in value)


@dataclass(frozen=True)
class InfiniteConfig:
    grid: PresentationGridConfig
    fog_start_m: float
    fog_end_m: float
    fog_color: tuple


def parse_infinite_config(config):
    if config is None:
        return None
    fields = {'rows', 'columns', 'spacing_xy_m', 'fog_start_m', 'fog_end_m', 'fog_color',
              'single_copy_entities'}
    if not isinstance(config, dict) or type(config.get('enabled')) is not bool:
        raise ValueError('presentation_infinite requires a mapping with boolean enabled')
    unknown = set(config) - fields - {'enabled'}
    if unknown:
        raise ValueError(f'presentation_infinite unknown fields: {sorted(unknown, key=str)}')
    if not config['enabled']:
        return None
    missing = fields - set(config)
    if missing:
        raise ValueError(f'presentation_infinite missing fields: {sorted(missing)}')
    try:
        grid = parse_presentation_grid_config(dict(enabled=True, rows=config['rows'], columns=config['columns'],
            spacing_xy_m=config['spacing_xy_m'], single_copy_entities=config['single_copy_entities']))
    except ValueError as exc:
        raise ValueError(f'presentation_infinite: {exc}') from exc
    if grid.rows < 3 or grid.columns < 3:
        raise ValueError('presentation_infinite needs at least 3x3 cells')
    start = _number(config['fog_start_m'], 'fog_start_m', 0)
    end = _number(config['fog_end_m'], 'fog_end_m', 0)
    if end <= start:
        raise ValueError('presentation_infinite.fog_end_m must exceed fog_start_m')
    color = _vector(config['fog_color'], 'fog_color', 3, 0)
    if max(color) > 1:
        raise ValueError('presentation_infinite.fog_color must lie in [0, 1]')
    return InfiniteConfig(grid, start, end, color)


def build_fog_shader(source, config):
    marker = 'outPosition = vec4(position, texture(samplerGbufferDepth, inUV).x);'
    if source.count(marker) != 1:
        raise RuntimeError('Unsupported SAPIEN composite shader layout for presentation_infinite fog')
    rgb = ', '.join(repr(float(x)) for x in config.fog_color)
    # PositionRaw is camera-space, so its length is the metric distance to the camera.
    fog = f'''
  float hallFog = texture(samplerGbufferDepth, inUV).x >= 1.0
      ? 1.0 : smoothstep({config.fog_start_m}, {config.fog_end_m}, length(position));
  outColor.rgb = mix(outColor.rgb, vec3({rgb}), hallFog);
  outColor.a = 1.0;
'''
    return source.replace(marker, marker + fog)


class InfinitePresentationGrid(PresentationGrid):
    def __init__(self, base_env, viewer, config):
        self.infinite = config
        self.shader_tmp = None
        self.original_shader_dir = viewer.shader_dir
        self.shader_installed = False
        super().__init__(base_env, viewer, config.grid)
        print(f'[PresentationInfinite] Original scene geometry and assets preserved; '
              f'fog={config.fog_start_m}..{config.fog_end_m} m; finite grid for central-camera orbit.')

    def configure_viewer(self):
        shader = Path(sapien.__file__).parent / 'vulkan_shader/default'
        if not shader.is_dir():
            raise RuntimeError('presentation_infinite requires the installed SAPIEN default raster shader pack')
        self.shader_tmp = tempfile.TemporaryDirectory(prefix='sim2real_hall_shader_')
        target = Path(self.shader_tmp.name) / 'shader'
        shutil.copytree(shader, target)
        shutil.copytree(shader.parent / 'common', target.parent / 'common')
        composite = target / 'composite0.frag'
        composite.write_text(build_fog_shader(composite.read_text(), self.infinite))
        # Even a failed shader switch may invalidate the previous render pipeline.
        self.shader_installed = True
        self.viewer.window.set_shader_dir(str(target))
        self.viewer.shader_dir = str(target)

    def close_effects(self):
        try:
            if self.shader_installed and not self.viewer.closed:
                self.viewer.window.set_shader_dir(self.original_shader_dir)
                self.viewer.shader_dir = self.original_shader_dir
        finally:
            if self.shader_tmp is not None:
                self.shader_tmp.cleanup()
                self.shader_tmp = None
