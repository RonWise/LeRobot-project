"""One versioned SO101 coordinate boundary; no robot I/O or fitted mechanical zeros.

Pure coordinate conversion is reversible and never clips. Driver execution is a
separate operation: Feetech/LeRobot 0.4.4 clamps gripper percent then truncates
encoder ticks. URDF limits are enforced separately by the simulator controller.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
from .contract import JOINTS

SCHEMA = 'so101_embodiment_v1'
RAD_PER_TICK = 2*np.pi/4095


def profile_digest(profile):
    value = {k:v for k,v in profile.items() if k != 'profile_id'}
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


class JointMapping:
    def __init__(self, profile):
        self.profile = deepcopy(profile)
        if profile.get('schema') != SCHEMA or profile.get('joint_names') != JOINTS:
            raise ValueError('Unknown profile schema or joint order')
        if profile.get('profile_id') != profile_digest(profile):
            raise ValueError('Profile digest mismatch')
        self.profile_id = profile['profile_id']
        self.scale = np.asarray(profile['scale_rad_per_unit'],float)
        self.offset = np.asarray(profile['offset_rad'],float)
        if self.scale.shape != (6,) or self.offset.shape != (6,) or not np.isfinite(np.r_[self.scale,self.offset]).all() or (self.scale == 0).any():
            raise ValueError('Invalid affine mapping')
        if profile.get('mapping_kind') != 'nominal_encoder_zero_2048':
            raise ValueError('Mechanical corrections require a separately qualified mapping implementation')
        # Do not accept a correctly rehashed but inconsistent affine/calibration pair.
        expected = self._affine(profile['follower_calibration'])
        if not (np.array_equal(self.scale,expected[0]) and np.array_equal(self.offset,expected[1])):
            raise ValueError('Mapping disagrees with follower calibration')

    @staticmethod
    def _affine(calibration):
        if set(calibration) != set(JOINTS):
            raise ValueError('Calibration must contain exactly six SO101 joints')
        lo=np.array([calibration[n]['range_min'] for n in JOINTS],float)
        hi=np.array([calibration[n]['range_max'] for n in JOINTS],float)
        modes=np.array([calibration[n]['drive_mode'] for n in JOINTS])
        if not np.isfinite(np.r_[lo,hi]).all() or np.any(hi<=lo) or not np.isin(modes,[0,1]).all():
            raise ValueError('Invalid calibration range or drive_mode')
        scale=np.r_[np.full(5,np.pi/180),(hi[5]-lo[5])/100*RAD_PER_TICK]
        offset=(np.r_[(lo[:5]+hi[:5])/2,lo[5]]-2048)*RAD_PER_TICK
        # Pinned Feetech applies drive_mode to RANGE_0_100, not DEGREES.
        if modes[5]:
            scale[5]*=-1;offset[5]=(hi[5]-2048)*RAD_PER_TICK
        return scale,offset

    @classmethod
    def from_calibration(cls, calibration, *, evidence=None):
        scale,offset=cls._affine(calibration)
        p=dict(schema=SCHEMA, joint_names=JOINTS, fps=20,
               policy_units=['deg']*5+['percent'], simulator_units=['rad']*6,
               mapping_kind='nominal_encoder_zero_2048', status='PROVISIONAL',
               mechanical_qualification='NOT_QUALIFIED; encoder zero and URDF zero correspondence assumed',
               homing_offset='Already applied in hardware, never added here',
               scale_rad_per_unit=scale.tolist(),offset_rad=offset.tolist(),
               follower_calibration=deepcopy(calibration), evidence=evidence or {},
               driver_semantics='LeRobot v0.4.4 Feetech: gripper clamp [0,100], int truncation; no degree range clamp',
               hardware_deployment_qualified=False)
        p['profile_id']=profile_digest(p)
        return cls(p)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def validate_simulation(self, root, config, key):
        """Allow task layouts to vary, but reject drift in the frozen embodiment."""
        import yaml
        root=Path(root);evidence=self.profile['evidence']
        if key != evidence.get('scene_key'):
            raise ValueError('Simulation scene key differs from coordinate profile')
        urdf=root/'assets/robots/so101/so101.urdf'
        if hashlib.sha256(urdf.read_bytes()).hexdigest() != evidence['source_sha256'].get('assets/robots/so101/so101.urdf'):
            raise ValueError('URDF changed since coordinate profile qualification')
        expected=evidence['scene_snapshot']['simulation']
        actual=yaml.safe_load((root/Path(config)).read_text())['local'][key]['simulation']
        # Keep the original coordinate profile and its digest intact. Only the
        # integration rate changed for the 20 Hz SO101 controller.
        recorded=expected.get('sim_config', {})
        if (recorded.get('control_freq') == 20 and recorded.get('sim_freq') == 100
                and actual.get('sim_config', {}).get('sim_freq') == 200):
            expected={**expected, 'sim_config': {**recorded, 'sim_freq': 200}}
        fields=('robot_uids','robot_base_pose','control_mode','sim_config',
                'sensor_configs','cameras_config','render_camera_eye','render_camera_target',
                'robot_base_pose_z_auto','scene_z_offset','sim_ground_offset','scene_json_path')
        for field in fields:
            if actual.get(field) != expected.get(field):
                raise ValueError('Simulation changed since coordinate profile: '+field)
        scene=expected['scene_json_path']
        if hashlib.sha256((root/scene).read_bytes()).hexdigest() != evidence['source_sha256'].get(scene):
            raise ValueError('Scene/camera JSON changed since coordinate profile')

    def validate_policy_contract(self, contract):
        if contract.get('fps') != 20:
            raise ValueError('Policy rate must be 20 Hz')
        for field,representation in [('action','absolute_joint_position_target'),('state','measured_joint_position')]:
            value=contract[field];self.check_names(value['names'])
            if value['units'] != ['deg']*5+['percent']:
                raise ValueError('Hardware policy units mismatch')
            if value['representation'] != representation:
                raise ValueError('Policy representation mismatch')
        if contract.get('coordinate_mapping',{}).get('profile_id') != self.profile_id:
            raise ValueError('Policy coordinate profile mismatch')

    def check_names(self,names):
        if [n.removesuffix('.pos') for n in names] != JOINTS:
            raise ValueError('Unexpected joint order')

    @staticmethod
    def _values(values):
        x=np.asarray(values,dtype=np.float64)
        if x.ndim<1 or x.shape[-1]!=6 or not np.isfinite(x).all():
            raise ValueError('Expected finite joint vectors [...,6]')
        return x

    def to_urdf(self, values):
        return self._values(values)*self.scale+self.offset

    def from_urdf(self, values):
        return (self._values(values)-self.offset)/self.scale

    def encoder_ticks(self, values):
        """Unrounded encoder coordinates, useful for checking recorded state lattice."""
        return self.to_urdf(values)/RAD_PER_TICK+2048

    def driver_command(self, values):
        """Emulate the pinned software command path, not physical servo dynamics."""
        requested=self._values(values)
        sent=requested.copy();sent[...,5]=np.clip(sent[...,5],0,100)
        # Evaluate the upstream formula directly to avoid floating-point movement
        # across integer boundaries introduced by a rad->tick roundtrip.
        cal=self.profile['follower_calibration']
        lo=np.array([cal[n]['range_min'] for n in JOINTS])
        hi=np.array([cal[n]['range_max'] for n in JOINTS])
        ticks=np.empty_like(sent)
        ticks[...,:5]=sent[...,:5]*4095/360+(lo[:5]+hi[:5])/2
        grip=100-sent[...,5] if cal['gripper']['drive_mode'] else sent[...,5]
        ticks[...,5]=lo[5]+grip/100*(hi[5]-lo[5])
        integral=np.trunc(ticks)
        actual=(integral-2048)*RAD_PER_TICK
        return actual,dict(gripper_saturated=(requested[...,5]!=sent[...,5]),
                           sent_hardware=sent,encoder_ticks=integral,
                           quantization_error_rad=actual-self.to_urdf(sent))

    def dataset_to_hardware(self, radians):
        """Lossless semantic migration only; never repair labels by saturation.

        Preserve ALL rows, including the final recorded action. Images/time/order
        and train-only statistics must be handled by the dataset pipeline.
        """
        x=self.from_urdf(radians)
        if np.any((x[...,5]<-1e-6)|(x[...,5]>100+1e-6)):
            raise ValueError('Simulation gripper lies outside native [0,100]; replay/recollection qualification required')
        return x.astype(np.float32)


class PolicyCoordinates:
    """Boundary for a hardware-coordinate policy and a radian simulation backend."""
    def __init__(self, mapping):
        self.mapping=mapping

    def observation(self, observation):
        result=dict(observation)
        state=self.mapping.from_urdf(observation['observation.state'])
        # Actual LeRobot gripper readback saturates RANGE_0_100. This adapter does
        # not assert the simulated joint could physically reach an out-of-range pose.
        state[...,5]=np.clip(state[...,5],0,100)
        result['observation.state']=state.astype(np.float32)
        return result

    def action(self, command):
        q,diagnostics=self.mapping.driver_command(command)
        return q.astype(np.float32),diagnostics
