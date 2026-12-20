"""Render-only replicas for the spectator viewer, isolated from sensor/physics scenes."""

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
import sapien


@dataclass(frozen=True)
class PresentationGridConfig:
    rows: int
    columns: int
    spacing_xy_m: tuple
    single_copy_entities: tuple

    def offsets(self):
        return [
            ((column - self.columns // 2) * self.spacing_xy_m[0],
             (row - self.rows // 2) * self.spacing_xy_m[1], 0.0)
            for row in range(self.rows) for column in range(self.columns)
        ]


class RenderOnlyScene(sapien.Scene):
    @property
    def physx_system(self):
        # Viewer contact/settings panels check this property even for visual scenes.
        return None


def parse_presentation_grid_config(config):
    if config is None:
        return None
    fields = {'rows', 'columns', 'spacing_xy_m', 'single_copy_entities'}
    if not isinstance(config, dict):
        raise ValueError('presentation_grid must be a mapping or null')
    unknown = set(config) - fields - {'enabled'}
    if unknown:
        raise ValueError(f'presentation_grid has unknown fields: {sorted(unknown, key=str)}')
    if type(config.get('enabled')) is not bool:
        raise ValueError('presentation_grid.enabled must be an explicit boolean')
    if not config['enabled']:
        return None
    if fields - set(config):
        raise ValueError(f'presentation_grid is missing fields: {sorted(fields - set(config))}')
    for name in ('rows', 'columns'):
        value = config[name]
        if type(value) is not int or value <= 0 or value % 2 == 0:
            raise ValueError(f'presentation_grid.{name} must be a positive odd integer')
    if config['rows'] * config['columns'] > 121:
        raise ValueError('presentation_grid supports at most 121 cells; large grids require GPU profiling')
    spacing = config['spacing_xy_m']
    if not isinstance(spacing, (list, tuple)) or len(spacing) != 2 or any(
        isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or x <= 0 for x in spacing
    ):
        raise ValueError('presentation_grid.spacing_xy_m must contain two positive finite distances')
    single = config['single_copy_entities']
    if not isinstance(single, (list, tuple)) or any(not isinstance(x, str) or not x for x in single):
        raise ValueError('presentation_grid.single_copy_entities must be a list of nonempty entity names')
    if len(set(single)) != len(single):
        raise ValueError('presentation_grid.single_copy_entities must not contain duplicates')
    return PresentationGridConfig(config['rows'], config['columns'], tuple(spacing), tuple(single))


def _clone_light(source):
    supported = (
        sapien.render.RenderDirectionalLightComponent,
        sapien.render.RenderPointLightComponent,
        sapien.render.RenderSpotLightComponent,
    )
    if type(source) not in supported:
        raise ValueError(f'presentation_grid does not support light type {type(source).__name__}')
    light = type(source)()
    for name in ('color', 'local_pose', 'shadow', 'shadow_near', 'shadow_far', 'shadow_map_size'):
        setattr(light, name, getattr(source, name))
    if isinstance(source, sapien.render.RenderDirectionalLightComponent):
        light.shadow_half_size = source.shadow_half_size
    if isinstance(source, sapien.render.RenderSpotLightComponent):
        light.inner_fov = source.inner_fov
        light.outer_fov = source.outer_fov
    if not source.is_enabled:
        light.disable()
    return light


class PresentationGrid:
    def __init__(self, base_env, viewer, config):
        if base_env.num_envs != 1:
            raise ValueError('presentation_grid requires a single simulation environment')
        self.source_scene = base_env.scene.sub_scenes[0]
        self.viewer = viewer
        self.closed = False
        self.bindings = []
        self.lights = []
        source_render = self.source_scene.render_system
        sources = list(source_render.render_bodies)
        if not sources:
            raise ValueError('presentation_grid source scene has no render bodies')
        missing = set(config.single_copy_entities) - {body.entity.name for body in sources}
        if missing:
            raise ValueError(f'presentation_grid.single_copy_entities not found: {sorted(missing)}')
        sources = self.prepare_sources(sources)
        self.scene = RenderOnlyScene(systems=[sapien.render.RenderSystem(source_render.device)])
        try:
            self.scene.ambient_light = source_render.ambient_light
            if source_render.cubemap is not None:
                self.scene.render_system.cubemap = source_render.cubemap
            # One common lighting rig, not N overlapping copies of each light.
            for source in source_render.lights:
                entity = sapien.Entity()
                entity.name = 'presentation_light'
                entity.add_component(_clone_light(source))
                self.scene.add_entity(entity)
                self.lights.append((source.entity, entity))
            for offset in config.offsets():
                for source in sources:
                    if not self.include_source(source, offset):
                        continue
                    if source.entity.name in config.single_copy_entities and any(offset):
                        continue
                    entity = sapien.Entity()
                    entity.name = f'presentation_{offset}_{source.entity.name}'
                    body = source.clone()
                    entity.add_component(body)
                    self.scene.add_entity(entity)
                    self.bindings.append((source, entity, body, np.asarray(offset)))
            self.populate_scene(config)
            self.sync(base_env)
            viewer.set_scene(self.scene)
            self.configure_viewer()
        except BaseException:
            self.close()
            raise
        print(
            f'[PresentationGrid] Enabled: {config.rows}x{config.columns}, spacing_xy_m={config.spacing_xy_m}, '
            f'render_bodies={len(self.bindings)}; synchronized visual replicas, no physics or sensor changes.'
        )

    def prepare_sources(self, sources):
        return sources

    def include_source(self, source, offset):
        return True

    def populate_scene(self, config):
        pass

    def configure_viewer(self):
        pass

    def close_effects(self):
        pass

    def sync(self, base_env):
        if self.closed:
            return
        if base_env.scene.sub_scenes[0] is not self.source_scene:
            raise RuntimeError('presentation_grid source scene changed; reinstall after environment reconfiguration')
        if base_env.gpu_sim_enabled:
            base_env.scene.px.sync_poses_gpu_to_cpu()
        for source, entity, body, offset in self.bindings:
            pose = source.entity.pose
            entity.pose = sapien.Pose(pose.p + offset, pose.q)
            body.visibility = source.visibility
            if source.is_enabled != body.is_enabled:
                body.enable() if source.is_enabled else body.disable()
        for source, entity in self.lights:
            entity.pose = source.pose
        self.scene.update_render()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if not self.viewer.closed and self.scene in self.viewer.scenes:
                self.viewer.set_scene(self.source_scene)
        finally:
            try:
                self.close_effects()
            finally:
                self.scene.clear()
                self.bindings.clear()
                self.lights.clear()


def install_presentation_grid(env, viewer, config, infinite_config=None):
    from .presentation_infinite import parse_infinite_config, InfinitePresentationGrid
    parsed = parse_presentation_grid_config(config)
    infinite = parse_infinite_config(infinite_config)
    if parsed is not None and infinite is not None:
        raise ValueError('presentation_grid and presentation_infinite are mutually exclusive')
    if infinite is not None:
        parsed = infinite
    if parsed is None:
        return
    if viewer is None:
        print('[PresentationGrid] No viewer (headless); presentation grid is inactive.')
        return
    if getattr(env.unwrapped, '_debug_presentation_grid', None) is not None:
        raise RuntimeError('presentation_grid already installed')
    cls = InfinitePresentationGrid if infinite is not None else PresentationGrid
    env.unwrapped._debug_presentation_grid = cls(env.unwrapped, viewer, parsed)


def sync_presentation_grid(env):
    grid = getattr(env.unwrapped, '_debug_presentation_grid', None)
    if grid is not None:
        grid.sync(env.unwrapped)


def close_presentation_grid(env):
    grid = getattr(env.unwrapped, '_debug_presentation_grid', None)
    if grid is not None:
        try:
            grid.close()
        finally:
            env.unwrapped._debug_presentation_grid = None
