"""Validate servo calibration before data collection."""

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']


def check_calibration(data):
    errors = []
    if not isinstance(data, dict) or set(data) != set(JOINTS):
        return ['calibration must contain exactly the six SO-101 joints']
    for i, name in enumerate(JOINTS, 1):
        row = data[name]
        fields = ['id', 'drive_mode', 'homing_offset', 'range_min', 'range_max']
        if not isinstance(row, dict) or any(type(row.get(k)) is not int for k in fields):
            errors.append(name + ': calibration fields must be integers')
            continue
        if row['id'] != i or row['drive_mode'] not in [0, 1]:
            errors.append(name + ': unexpected motor ID or drive mode')
        if not 0 <= row['range_min'] < row['range_max'] <= 4095:
            errors.append(name + ': invalid STS3215 calibrated range')
    return errors
