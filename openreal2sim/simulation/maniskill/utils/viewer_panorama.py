"""Opt-in viewer panorama; hemisphere mode preserves the simulation floor."""

import math
from numbers import Real
from pathlib import Path
import shutil
import tempfile

from PIL import Image
import sapien


def parse_panorama_sphere_config(config):
    if config is None:
        return None
    if not isinstance(config, dict) or set(config) - {'enabled', 'center', 'radius_m', 'hemisphere'}:
        raise ValueError('panorama_sphere must be a mapping with enabled, center, radius_m, optional hemisphere')
    if type(config.get('enabled')) is not bool:
        raise ValueError('panorama_sphere.enabled must be an explicit boolean')
    if 'hemisphere' in config and type(config['hemisphere']) is not bool:
        raise ValueError('panorama_sphere.hemisphere must be an explicit boolean')
    if not config['enabled']:
        return None
    center, radius = config.get('center'), config.get('radius_m')
    finite = lambda x: isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)
    if not isinstance(center, (list, tuple)) or len(center) != 3 or not all(finite(x) for x in center):
        raise ValueError('panorama_sphere.center must contain three finite world coordinates')
    if not finite(radius) or radius <= 0:
        raise ValueError('panorama_sphere.radius_m must be positive and finite')
    result = dict(center=tuple(float(x) for x in center), radius_m=float(radius))
    if 'hemisphere' in config:
        result['hemisphere'] = config['hemisphere']
    return result


def validate_sphere_camera(position, sphere):
    if sphere is None:
        return
    distance = math.sqrt(sum((float(x) - c) ** 2 for x, c in zip(position, sphere['center'])))
    if not math.isfinite(distance) or distance >= sphere['radius_m']:
        raise ValueError(f'panorama_sphere requires camera inside the sphere: distance={distance}, radius_m={sphere["radius_m"]}')


def validate_panorama(path, yaw_deg):
    if not math.isfinite(float(yaw_deg)):
        raise ValueError('panorama_yaw_deg must be finite')
    if path is None:
        if yaw_deg != 0:
            raise ValueError('--panorama_yaw_deg requires --panorama_background')
        return
    with Image.open(path) as image:
        if image.format not in ('PNG', 'JPEG') or image.width != image.height * 2:
            raise ValueError('panorama_background requires a 2:1 equirectangular PNG/JPEG')
        image.verify()


def build_panorama_shader(source, yaw_deg, ground_shape_ids=(), sphere=None):
    if not math.isfinite(float(yaw_deg)):
        raise ValueError('panorama_yaw_deg must be finite')
    marker = 'outPosition = vec4(position, texture(samplerGbufferDepth, inUV).x);'
    version = '#version 450'
    if source.count(marker) != 1 or source.count(version) != 1:
        raise RuntimeError('Unsupported SAPIEN composite shader layout for panorama background')
    if any(type(value) is not int or value <= 0 or value > 0xffffffff for value in ground_shape_ids):
        raise ValueError('Ground shape IDs must be positive uint32 integers')
    sphere_projection = ''
    hemisphere = False
    if sphere is not None:
        sphere = parse_panorama_sphere_config(dict(sphere, enabled=True))
        hemisphere = sphere.get('hemisphere', False)
        center = ', '.join(repr(x) for x in sphere['center'])
        sphere_projection = f'''
    vec3 sphereCenter = vec3({center});
    vec3 offset = cameraBuffer.viewMatrixInverse[3].xyz - sphereCenter;
    float b = dot(offset, direction);
    // Camera is checked to be inside: the positive exit root is the visible shell.
    float distanceToSphere = -b + sqrt(max(0.0, b * b + {sphere['radius_m'] ** 2} - dot(offset, offset)));
    direction = normalize(offset + distanceToSphere * direction);
'''
    # The dome never paints over the floor. Clip at the shell's world equator,
    # not the camera horizon, so translating the camera does not move the cut.
    ground_test = 'false' if hemisphere else (' || '.join(f'seg.x == {value}u' for value in ground_shape_ids) or 'false')
    shell_guard = 'if (direction.z >= 0.0) {' if hemisphere else ''
    shell_guard_end = '}' if hemisphere else ''
    source = source.replace(version, version + '\nlayout(set = 0, binding = 8) uniform sampler2D samplerPanorama;')
    return source.replace(marker, marker + f'''
  bool panoramaGround = {ground_test};
  if ((texture(samplerGbufferDepth, inUV).x >= 1.0 || panoramaGround) &&
      texture(samplerLineDepth, inUV).x >= 1.0 &&
      texture(samplerPointDepth, inUV).x >= 1.0) {{
    vec4 ray = cameraBuffer.projectionMatrixInverse * vec4(inUV * 2.0 - 1.0, 0.5, 1.0);
    vec3 direction = normalize(mat3(cameraBuffer.viewMatrixInverse) * (ray.xyz / ray.w));
    {sphere_projection}
    {shell_guard}
    // SAPIEN camera looks along +X with +Y to the LEFT; panorama U grows right.
    float longitude = {math.radians(float(yaw_deg))} - atan(direction.y, direction.x);
    float latitude = asin(clamp(direction.z, -1.0, 1.0));
    vec2 panoUV = vec2(fract(longitude / 6.28318530718 + 0.5),
                       clamp(0.5 - latitude / 3.14159265359, 0.0, 1.0));
    float halfTexel = 0.5 / float(textureSize(samplerPanorama, 0).y);
    panoUV.y = clamp(panoUV.y, halfTexel, 1.0 - halfTexel);
    outColor = vec4(texture(samplerPanorama, panoUV).rgb, 1.0);
    {shell_guard_end}
  }}
''')


class ViewerPanorama:
    def __init__(self, viewer, path, yaw_deg, ground_shape_ids=(), sphere=None):
        validate_panorama(path, yaw_deg)
        self.viewer = viewer
        self.sphere = None if sphere is None else parse_panorama_sphere_config(dict(sphere, enabled=True))
        hemisphere = self.sphere is not None and self.sphere.get('hemisphere', False)
        if hemisphere:
            ground_shape_ids = ()
        self.validate_camera()
        self.original_shader = viewer.shader_dir
        if Path(self.original_shader).name != 'default':
            raise ValueError('panorama_background requires the default raster viewer shader; refusing to replace a custom shader')
        self.closed = False
        self.switched = False
        self.tmp = tempfile.TemporaryDirectory(prefix='sim2real_panorama_shader_')
        try:
            source = Path(sapien.__file__).parent / 'vulkan_shader/default'
            target = Path(self.tmp.name) / 'shader'
            shutil.copytree(source, target)
            shutil.copytree(source.parent / 'common', target.parent / 'common')
            composite = target / 'composite0.frag'
            composite.write_text(build_panorama_shader(composite.read_text(), yaw_deg, ground_shape_ids, self.sphere))
            # Composite already outputs display RGB: do not apply another sRGB decode/gamma.
            self.texture = sapien.render.RenderTexture2D(str(path), srgb=False, address_mode='repeat')
            self.switched = True
            viewer.window.set_shader_dir(str(target))
            viewer.shader_dir = str(target)
            viewer.window.set_camera_texture('Panorama', self.texture)
        except BaseException:
            self.close()
            raise
        print(f'[ViewerPanorama] Enabled: {path}, yaw_deg={yaw_deg}, '
              f'sphere={self.sphere if self.sphere is not None else "infinite"}, '
              f'floor_mode={"preserved" if hemisphere else "panorama"}, '
              f'hidden_ground_shape_ids={ground_shape_ids}; viewer sky/floor only, no sensor/physics changes.')

    def validate_camera(self):
        if self.sphere is not None:
            validate_sphere_camera(self.viewer.window.get_camera_pose().p, self.sphere)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.switched and not self.viewer.closed:
                self.viewer.window.set_shader_dir(self.original_shader)
                self.viewer.shader_dir = self.original_shader
        finally:
            self.tmp.cleanup()


def get_viewer_ground_shape_ids(base_env, viewer):
    if base_env.num_envs != 1:
        raise ValueError('panorama_background requires a single simulation environment')
    ground = getattr(base_env, 'ground', None)
    if ground is None or not ground._objs:
        raise RuntimeError('panorama_background cannot identify the utility ground actor')
    grid = getattr(base_env, '_debug_presentation_grid', None)
    if grid is not None:
        scene = grid.scene
        bodies = [body for source, _, body, _ in grid.bindings if source.entity in ground._objs]
    else:
        scene = base_env.scene.sub_scenes[0]
        bodies = [body for body in scene.render_system.render_bodies if body.entity in ground._objs]
    if len(viewer.scenes) != 1 or viewer.scene is not scene:
        raise RuntimeError('panorama_background viewer scene does not match the active scene')
    # Match only the dedicated ground actor, never table/background mesh names.
    # Composite replacement leaves collision, depth, segmentation and sensors untouched.
    ids = tuple(sorted({int(shape.per_scene_id) for body in bodies for shape in body.render_shapes}))
    if not ids or min(ids) <= 0:
        raise RuntimeError('panorama_background cannot resolve utility ground render shape IDs')
    return ids


def install_viewer_panorama(env, viewer, path, yaw_deg=0, sphere=None):
    if path is None:
        if sphere is not None:
            raise ValueError('panorama_sphere requires --panorama_background')
        return
    if viewer is None:
        raise ValueError('panorama_background requires a viewer')
    if getattr(env.unwrapped, '_debug_viewer_panorama', None) is not None:
        raise RuntimeError('Viewer panorama already installed')
    ground_ids = get_viewer_ground_shape_ids(env.unwrapped, viewer)
    env.unwrapped._debug_viewer_panorama = ViewerPanorama(viewer, path, yaw_deg, ground_ids, sphere)


def validate_viewer_panorama_camera(env):
    effect = getattr(env.unwrapped, '_debug_viewer_panorama', None)
    if effect is not None:
        effect.validate_camera()


def close_viewer_panorama(env):
    effect = getattr(env.unwrapped, '_debug_viewer_panorama', None)
    if effect is not None:
        try:
            effect.close()
        finally:
            env.unwrapped._debug_viewer_panorama = None
