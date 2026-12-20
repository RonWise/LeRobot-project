"""Resolve frozen scene inputs without importing SAPIEN or opening a simulator."""
import json
from pathlib import Path
import shlex
import struct
from urllib.parse import unquote, urlsplit
import yaml
from .contract import ROOT, sha

# File-valued runtime fields (not the unrelated qualification/evidence section).
PATH_FIELDS = {'scene_json_path','mesh_path','collision_mesh_path','background_image',
               'registered','original','optimized','collision','grasps','hybrid_trajs',
               'simple_trajs','urdf_path','texture','texture_path','material_path',
               'intrinsics_path','extrinsics_path','camera_config_path'}


def _path(value, base, root):
    p = Path(value)
    if str(p).startswith('/app/'):
        p = root / str(p)[5:]
    elif not p.is_absolute():
        p = base / p
    p = p.resolve()
    if not p.is_relative_to(root):
        raise ValueError('Runtime dependency outside shared /app: ' + str(p))
    if not p.is_file():
        raise FileNotFoundError('Runtime dependency missing: ' + str(p))
    return p


def _references(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key == 'bg_collision_mesh':
                continue  # Its relative path uses a different base directory.
            if isinstance(child, str) and child and (key in PATH_FIELDS or key.endswith(('_path','_file'))):
                yield child
            else:
                yield from _references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _references(child)


def _gltf_json(path):
    if path.suffix.lower() == '.gltf':
        return json.loads(path.read_text())
    with path.open('rb') as f:
        header = f.read(12)
        if len(header) != 12:
            raise ValueError('Invalid GLB: ' + str(path))
        magic, version, length = struct.unpack('<III', header)
        if magic != 0x46546c67 or version != 2 or length != path.stat().st_size:
            raise ValueError('Invalid GLB header: ' + str(path))
        chunk = f.read(8)
        if len(chunk) != 8:
            raise ValueError('Missing GLB JSON chunk: ' + str(path))
        size, kind = struct.unpack('<II', chunk)
        if kind != 0x4e4f534a or size > length - 20:
            raise ValueError('Invalid GLB JSON chunk: ' + str(path))
        return json.loads(f.read(size))


def _uris(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key == 'uri' and isinstance(child, str):
                yield child
            else:
                yield from _uris(child)
    elif isinstance(value, list):
        for child in value:
            yield from _uris(child)


def _asset_dependencies(path, root):
    ext = path.suffix.lower()
    if ext in ('.glb', '.gltf'):
        for uri in _uris(_gltf_json(path)):
            if uri.startswith('data:'):
                continue
            parts = urlsplit(uri)
            if parts.scheme or parts.netloc or parts.query or parts.fragment:
                raise ValueError('Non-local asset URI cannot be frozen: ' + uri)
            yield _path(unquote(parts.path), path.parent, root)
    elif ext in ('.obj', '.mtl'):
        for line in path.read_text().splitlines():
            words = shlex.split(line, comments=True)
            if not words:
                continue
            if ext == '.obj' and words[0] == 'mtllib':
                for name in words[1:]:
                    yield _path(name, path.parent, root)
            elif ext == '.mtl' and (words[0].lower().startswith('map_') or words[0].lower() in ('bump','disp','decal','refl','norm')):
                # MTL options precede the texture filename; quoted names may contain spaces.
                yield _path(words[-1], path.parent, root)


def scene_dependencies(config, key, *, root=ROOT):
    root = Path(root).resolve()
    config = _path(config, root, root)
    document = yaml.safe_load(config.read_text())
    simulation = document['local'][key]['simulation']
    scene_path = _path(simulation['scene_json_path'], root, root)
    scene = json.loads(scene_path.read_text())
    pending = {config, scene_path}
    for value in (simulation, scene):
        pending.update(_path(name, root, root) for name in _references(value))
    collision = simulation.get('bg_collision_mesh')
    if collision:
        # The scene-task geometry loader resolves against scene.json's folder;
        # the environment uses the visual background's folder. Bind both when
        # they differ, so neither physical geometry path can change unnoticed.
        pending.add(_path(collision, scene_path.parent, root))
        bg = scene.get('background', {})
        visual = bg.get('registered') or bg.get('original')
        if visual:
            pending.add(_path(collision, _path(visual, root, root).parent, root))
    files = set()
    while pending:
        path = pending.pop()
        if path in files:
            continue
        files.add(path)
        pending.update(_asset_dependencies(path, root))
    return files


def runtime_sources(*, root=ROOT):
    root = Path(root).resolve()
    # Robot, controllers, scene loader, viewer and the full collector/exporter
    # dependency chain; no caches, generated reports or output artifacts.
    files = {p for folder in ('openreal2sim','mani_skill') for p in (root/folder).rglob('*.py') if p.is_file()}
    files.update(p for p in (root/'assets/robots/so101').rglob('*') if p.is_file())
    return files


def verify_dependencies(plan, required, *, root=ROOT, verify_files=True):
    root = Path(root).resolve()
    names = {str(_path(p, root, root).relative_to(root)) for p in required}
    missing = names - set(plan['source_hashes'])
    if missing:
        raise ValueError('Unbound runtime dependencies; prepare a new protocol: ' + ', '.join(sorted(missing)))
    if verify_files:
        for name in sorted(names):
            if sha(root/name) != plan['source_hashes'][name]:
                raise ValueError('Frozen input changed: ' + name)
