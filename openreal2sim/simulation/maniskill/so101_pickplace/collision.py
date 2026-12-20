"""Build MPlib collision geometry directly from PhysX cooked convex shapes."""
from pathlib import Path
import xml.etree.ElementTree as ET
import hashlib,json,shutil,os
import numpy as np
import trimesh
from .config import ROOT

def prepare_collision_cache(agent,output):
    output=Path(output);(output/'meshes').mkdir(parents=True,exist_ok=True)
    source=ROOT/'assets/robots/so101';tree=ET.parse(source/'so101.urdf');rows=[]
    for link in tree.findall('link'):
        for v in link.findall('visual/geometry/mesh'):v.set('filename',str(source/v.get('filename')))
        for c in link.findall('collision'):link.remove(c)
        shapes=agent.robot.links_map[link.get('name')]._objs[0].get_collision_shapes()
        for i,shape in enumerate(shapes):
            vertices=np.array(shape.vertices)*np.array(shape.scale)
            T=shape.local_pose.to_transformation_matrix();vertices=vertices@T[:3,:3].T+T[:3,3]
            hull=trimesh.Trimesh(vertices=vertices,faces=np.array(shape.triangles),process=False).convex_hull
            name=f"{link.get('name')}_{i}.stl";out=output/'meshes'/name;hull.export(out);shutil.copyfile(out,str(out)+'.convex.stl')
            exported=trimesh.load(out,force='mesh')
            delta=float(np.max(np.min(np.linalg.norm(vertices[:,None]-exported.vertices[None,:],axis=-1),axis=1)))
            c=ET.SubElement(link,'collision');ET.SubElement(c,'origin',xyz='0 0 0',rpy='0 0 0')
            ET.SubElement(ET.SubElement(c,'geometry'),'mesh',filename='meshes/'+name)
            rows.append(dict(link=link.get('name'),shape=i,physx_type=type(shape).__name__,vertices=len(vertices),
                export_vertex_max_error_m=delta,contact_offset=shape.contact_offset,rest_offset=shape.rest_offset))
    tree.write(output/'so101.urdf',encoding='utf-8',xml_declaration=True);shutil.copyfile(source/'so101.srdf',output/'so101.srdf')
    provenance=dict(source_urdf_sha256=hashlib.sha256((source/'so101.urdf').read_bytes()).hexdigest(),
                    construction='Cooked PhysX convex vertices transformed into link frames; joint frames and limits unchanged.',shapes=rows)
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return output/'so101.urdf'


def planning_urdf(source, output, limits):
    """Narrow only the planning copy. The PhysX asset and cooked cache stay intact."""
    from openreal2sim.learning.so101.contract import JOINTS
    limits=np.asarray(limits, dtype=float)
    if limits.shape!=(6,2) or not np.isfinite(limits).all() or np.any(limits[:,0]>=limits[:,1]):
        raise ValueError('Invalid planning limits')
    tree=ET.parse(source)
    for name,(lo,hi) in zip(JOINTS,limits):
        node=tree.find(f"./joint[@name='{name}']/limit")
        if node is None or lo<float(node.get('lower')) or hi>float(node.get('upper')):
            raise ValueError('Planning bounds must stay inside the cooked URDF for '+name)
        node.set('lower',str(lo))
        node.set('upper',str(hi))
    for mesh in tree.findall('.//mesh'):
        filename=Path(mesh.get('filename'))
        if not filename.is_absolute():
            mesh.set('filename',os.path.relpath(source.parent/filename,output))
    output.mkdir(parents=True,exist_ok=True)
    target=output/source.name
    if target.resolve()==source.resolve():
        raise ValueError('Cannot overwrite the cooked URDF')
    shutil.copyfile(source.with_suffix('.srdf'),target.with_suffix('.srdf'))
    tree.write(target,encoding='utf-8',xml_declaration=True)
    return target
