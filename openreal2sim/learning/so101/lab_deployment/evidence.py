"""Validate completed checks, separately for the follower and the camera rig."""
import hashlib
import json
from pathlib import Path

import numpy as np

from ..contract import JOINTS


def hash_json(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def scopes(config):
    mechanical = {k: config.get(k) for k in ('robot', 'absolute_limits_native', 'max_relative_target')}
    if 'calibration_transfer' in config:
        mechanical['calibration_transfer'] = config['calibration_transfer']
    camera = {k: config.get(k) for k in ('cameras', 'max_camera_age_s', 'max_camera_skew_s')}
    return {'mechanics': hash_json(mechanical), 'capture': hash_json([mechanical, camera])}


def motion_delta(start, end, joint, delta, grip_ticks):
    i = JOINTS.index(joint)
    diffs = np.asarray(end, float) - np.asarray(start, float)
    if diffs.shape != (6,) or not np.isfinite(diffs).all() or not np.isfinite(delta):
        raise ValueError('Некорректное измерение сустава.')
    ticks = np.array([4095/360]*5 + [grip_ticks/100])
    moved = np.abs(diffs) * ticks
    if diffs[i] * delta <= 0:
        raise ValueError('Энкодер не подтвердил движение в заданную сторону.')
    if moved[i] > abs(delta)*ticks[i] + 1:
        unit = 'п. п.' if joint == 'gripper' else '°'
        raise ValueError(f'{joint} {delta:+g}{unit}, измерено {diffs[i]:+.3f}{unit}. '
                         f'Предел с одним отсчётом {abs(delta)+1/ticks[i]:.3f}{unit}.')
    if np.max(np.delete(moved, i)) >= moved[i]:
        raise ValueError('Другой привод сдвинулся не меньше проверяемого.')
    return float(diffs[i])


def legacy_reviews(session):
    """Reuse only original files covered by a recorded operator review, never infer approval."""
    for path in sorted(session.glob('attempts/*/attempt.json')):
        item = json.loads(path.read_text())
        review = item.get('run_review') or {}
        if not review.get('operator_reviewed') or not review.get('review_note') or item.get('dry_run'):
            continue
        config = item['session_config']
        encoded = (json.dumps(config, indent=2, ensure_ascii=False)+'\n').encode()
        # The old writer used this exact serialization. Unknown formats fail closed.
        if hashlib.sha256(encoded).hexdigest() != review['context'].get('config_sha256'):
            continue
        if 'mechanics' not in review['context']:
            yield path, review, scopes(config)


def validate_probe(events, review, grip_ticks, legacy):
    commands = [e for e in events if e['event'] == 'test_command']
    if len(commands) != 1 or events[-1]['event'] != 'stop_hold':
        raise ValueError('Незавершённая проба')
    command = commands[0]
    joint, delta = command['joint'], command['delta']
    if joint not in JOINTS:
        raise ValueError(f'Неизвестный сустав {joint}')
    after = events[events.index(command)+1:]
    samples = np.asarray([e['native'] for e in after if e['event']=='measured'],float)
    start = np.asarray(command['start'],float)
    if samples.shape!=(20,6) or start.shape!=(6,) or not np.isfinite(samples).all():
        raise ValueError('Нет полного ряда измерений')
    if not 0 < abs(delta) <= 1:
        unit = 'п. п.' if joint == 'gripper' else '°'
        idx = JOINTS.index(joint)
        change = samples[-1, idx] - start[idx]
        raise ValueError(f'{joint} {delta:+g}{unit}, измерено {change:+.3f}{unit}. '
                         f'Вне стандартного диапазона пробы, допустимый модуль команды до 1{unit}.')
    if any(e['event'] in ('step_interrupted','hold_failed','disconnect_failed') for e in events):
        raise ValueError('Проба прервана')
    goal = start.copy()
    goal[JOINTS.index(joint)] += delta
    sent = [command['sent'][n+'.pos'] for n in JOINTS]
    if not np.allclose(sent,goal,atol=1.e-6,rtol=0):
        raise ValueError('Изменена цель пробы')
    readbacks = [e for e in after if e['event']=='probe_goal_readback']
    if not legacy and len(readbacks)!=1:
        raise ValueError('Нет подтверждения цели')
    for r in readbacks:
        if r['joint']!=joint or r['actual']!=r['expected']:
            raise ValueError('Цель не подтверждена')
    index = JOINTS.index(joint)
    ticks = grip_ticks/100 if joint == 'gripper' else 4095/360
    progress = (samples[:,index]-start[index])*np.sign(delta)*ticks
    if np.min(progress) < -1-1e-6:
        raise ValueError('Промежуточное движение против команды больше одного отсчёта')
    motion_delta(start,samples[-1],joint,delta,grip_ticks)
    held = [events[-1]['native'][n] for n in JOINTS]
    change = motion_delta(start,held,joint,delta,grip_ticks)
    if not legacy and any(e['event']=='probe_start' for e in events):
        post = events[-1].get('post_hold_native')
        if not post:raise ValueError('Нет показаний после удержания')
        change = motion_delta(start,[post[n] for n in JOINTS],joint,delta,grip_ticks)
    # A local test is reviewed together with all other directions at qualify.
    if review is not None and (review.get('accepted') is not True or review['joint']!=joint
          or review['delta']!=delta or abs(review['measured_delta']-change)>1.e-6
          or not np.isfinite(review['measured_delta'])):
        raise ValueError('Подтверждение не соответствует пробе')
    return joint, 1 if delta>0 else -1


def previous_directions(session, expected, digest, issues, *, approved=None, exclude=()):
    """Only operator-reviewed historical probes. Never reuse readbacks or permission."""
    s = Path(session) / "previous"
    if not s.is_dir():
        raise ValueError("No previous session linked")
    evidence, seen = {}, set()
    for path, review, hashes in legacy_reviews(s):
        context = review["context"]
        if hashes["mechanics"] != expected["mechanics"] or any(
            not expected.get(k) or expected[k] != context.get(k)
            for k in ("profile_sha256", "robot_calibration_sha256")
        ):
            continue
        for key, sha in review["evidence"].items():
            rel = Path(key)
            if (len(rel.parts) != 3 or rel.parts[0] != "checks" or rel.parts[1] in (".", "..")
                    or rel.name != "joint_test.jsonl" or key in evidence):
                continue
            log = s / rel
            ctx = log.with_name("context.json")
            ctx_key = str(ctx.relative_to(s))
            if approved is not None and any('previous/' + str(p.relative_to(s)) not in approved
                                            for p in (path, log, ctx)):
                continue
            if not (log.is_file() and ctx.is_file() and digest(log) == sha
                    and review["evidence"].get(ctx_key) == digest(ctx)
                    and json.loads(ctx.read_text()) == context):
                continue
            try:
                events = [json.loads(line) for line in log.read_text().splitlines()]
                direction = validate_probe(events, None, expected["gripper_ticks"], legacy=True)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                issues[rel.parent.name] = str(exc)
                continue
            if direction in exclude:continue
            seen.add(direction)
            evidence[key] = sha
            evidence[ctx_key] = digest(ctx)
            evidence[str(path.relative_to(s))] = digest(path)
    return {"previous/" + k: v for k, v in evidence.items()}, seen
