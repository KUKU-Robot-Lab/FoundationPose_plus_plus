import types
import warnings

import numpy as np
import pytest

from perception_plus_plus_core.fp_adapter import foundationpose_plus_plus as fpp
from perception_plus_plus_core.fp_adapter.foundationpose_plus_plus import (
    FoundationPosePlusPlusAdapter, canonical_rotation, continue_rotation, symmetry_tfs,
)


def _rot(axis, deg):
    """Rodrigues (numpy 만)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.deg2rad(deg)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def _random_rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    return q if np.linalg.det(q) > 0 else -q


def _twist_deg(r0, r1, axis):
    """r0→r1 의 축 둘레 회전(축 방향 변화는 최소 회전으로 뺀 나머지)."""
    a = np.asarray(axis, float)
    q = r0.T @ fpp._min_rotation(r1 @ a, r0 @ a) @ r1
    p = fpp._perpendicular(a)
    qp = q @ p
    return np.degrees(np.arctan2(a @ np.cross(p, qp), p @ qp))


def test_symmetry_tfs_counts_and_are_rotations():
    tfs = symmetry_tfs([0, 0, 1], flip=False, step_deg=10)
    assert tfs.shape == (36, 4, 4) and np.allclose(tfs[0], np.eye(4))
    flip = symmetry_tfs([0, 1, 0], flip=True, step_deg=10)
    assert flip.shape == (72, 4, 4)
    for t in flip:
        assert np.allclose(t[:3, :3] @ t[:3, :3].T, np.eye(3)) and np.isclose(np.linalg.det(t[:3, :3]), 1)
    assert np.allclose(flip[36][:3, :3] @ [0, 1, 0], [0, -1, 0])


def test_canonical_rotation_drops_twist_and_keeps_axis():
    rng = np.random.default_rng(0)
    for axis in ([0, 0, 1], [0, 1, 0]):
        for _ in range(100):
            r = _random_rot(rng)
            c = canonical_rotation(r, axis)
            assert np.allclose(c @ c.T, np.eye(3)) and np.allclose(c @ axis, r @ axis)
            if np.dot(r @ axis, [0, 1, 0]) < 0.99:     # 기준 반대편(-ref_up) 바로 근처만 불연속 — 추적 중엔 continue_rotation
                assert np.allclose(canonical_rotation(r @ _rot(axis, rng.uniform(0, 360)), axis), c, atol=1e-8)


def test_canonical_rotation_flip_merges_upside_down():
    rng = np.random.default_rng(1)
    for _ in range(50):
        r = _random_rot(rng)
        c = canonical_rotation(r, [0, 0, 1], flip=True)
        assert np.dot(c @ [0, 0, 1], [0, -1, 0]) >= 0
        upside = r @ _rot([1, 0, 0], 180) @ _rot([0, 0, 1], rng.uniform(0, 360))
        if abs(np.dot(r @ [0, 0, 1], [0, -1, 0])) > 1e-3:   # 적도 위 반구 경계는 등록 한 번만 정한다
            assert np.allclose(canonical_rotation(upside, [0, 0, 1], flip=True), c, atol=1e-8)


def test_continue_rotation_tilt_path_0_to_170_has_no_twist_jump():
    """서 있는 병(축 = 영상 위쪽)을 0→170° 천천히 기울인다(축이 -ref_up 을 지나간다). 매 프레임 refiner 가 twist 를
    아무렇게나 내놓아도 고정 회전의 프레임 간 twist 는 0 이고 축은 따라간다."""
    rng = np.random.default_rng(2)
    axis = np.array([0.0, 0.0, 1.0])
    upright = fpp._min_rotation(axis, np.array([0.0, -1.0, 0.0]))
    prev = canonical_rotation(upright, axis)
    for tilt in np.arange(0.5, 170.01, 0.5):
        raw = _rot([1, 0.3, 0], tilt) @ upright @ _rot(axis, rng.uniform(0, 360))
        fixed = continue_rotation(prev, raw, axis)
        assert np.allclose(fixed @ axis, raw @ axis)
        assert abs(_twist_deg(prev, fixed, axis)) < 1e-6
        prev = fixed


def test_continue_rotation_flip_does_not_alternate_at_equator():
    rng = np.random.default_rng(3)
    axis = np.array([0.0, 0.0, 1.0])
    horizontal = fpp._min_rotation(axis, np.array([1.0, 0.0, 0.0]))
    prev = canonical_rotation(horizontal, axis, flip=True)
    for i in range(200):   # 수평 근처에서 ±3° 흔들리고 refiner 가 가끔 뒤집힌 해를 낸다
        raw = _rot([0, 0, 1], 3 * np.sin(i)) @ horizontal @ _rot(axis, rng.uniform(0, 360))
        if i % 7 == 0:
            raw = raw @ _rot([1, 0, 0], 180)
        fixed = continue_rotation(prev, raw, axis, flip=True)
        assert np.degrees(np.arccos(np.clip((fixed @ axis) @ (prev @ axis), -1, 1))) < 10
        prev = fixed


def test_adapter_validates_symmetry_inputs():
    assert FoundationPosePlusPlusAdapter(symmetry_axis=[0, 0, 0]).symmetry is None
    assert FoundationPosePlusPlusAdapter(symmetry_axis=None).symmetry is None
    s = FoundationPosePlusPlusAdapter(symmetry_axis=[0, 0, 2], symmetry_step_deg=10).symmetry
    assert np.allclose(s[0], [0, 0, 1])
    for bad in ({"symmetry_axis": [0, 1]}, {"symmetry_axis": [0, np.nan, 1]},
                {"symmetry_axis": [0, 0, 1], "symmetry_step_deg": 0},
                {"symmetry_axis": [0, 0, 1], "symmetry_step_deg": 7}):
        with pytest.raises(ValueError):
            FoundationPosePlusPlusAdapter(**bad)
    with pytest.warns(UserWarning):
        FoundationPosePlusPlusAdapter(engine=object(), symmetry_axis=[0, 0, 1])


def _fake_engine(symmetry, shift=(0.0, 0.0, 0.0)):
    """upstream 없이 _UpstreamEngine.initialize 를 돌린다 — FoundationPose 생성·reset_object 에 넘긴 kwargs 를 모은다."""
    calls = []

    class Estimator:
        pose_last = None

        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def reset_object(self, **kwargs):
            calls.append(("reset_object", kwargs))

        def register(self, **kwargs):
            return np.eye(4)

    engine = object.__new__(fpp._UpstreamEngine)
    engine.symmetry = symmetry
    engine.symmetry_kwargs = {} if symmetry is None else {"symmetry_tfs": symmetry_tfs(symmetry[0])}
    engine.fixed_rotation = None
    engine.estimator = engine.cutie = None
    engine.FoundationPose = Estimator
    engine.Cutie = lambda: types.SimpleNamespace(initialize=lambda *a, **k: None)
    engine.Scorer = engine.Refiner = lambda: None
    engine.dr = types.SimpleNamespace(RasterizeCudaContext=lambda: None)
    engine.Kalman = lambda noise: types.SimpleNamespace(initiate=lambda arr: (arr, None))
    engine.noise, engine.est_iter = 0.05, 1
    engine.get_pose_array = lambda pose: np.zeros(6)
    engine._fix_twist = lambda: np.eye(4)
    vertices = np.array([[-1, -1, -1], [1, 1, 1]], float) * 0.03 + np.asarray(shift)
    engine._load_mesh = lambda spec: types.SimpleNamespace(vertices=vertices, vertex_normals=vertices)
    intr = types.SimpleNamespace(matrix=np.eye(3))
    for _ in range(2):   # 첫 번째 = FoundationPose(...), 두 번째 = 재등록 reset_object(...)
        engine.initialize(None, None, np.ones((2, 2), bool), intr, types.SimpleNamespace(path="m.obj"))
    return calls


def test_off_does_not_pass_symmetry_tfs_upstream():
    calls = _fake_engine(None)
    assert [c[0] for c in calls] == ["init", "reset_object"]
    assert all("symmetry_tfs" not in kwargs for _, kwargs in calls)


def test_on_passes_symmetry_tfs_and_warns_off_axis_mesh():
    on = (np.array([0.0, 0.0, 1.0]), False, 10.0, np.array([0.0, -1.0, 0.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")       # 중심이 축 위(0,0,0)면 경고 없음
        calls = _fake_engine(on)
    assert all(kwargs["symmetry_tfs"].shape == (36, 4, 4) for _, kwargs in calls)
    with pytest.warns(UserWarning, match="대칭축"):
        _fake_engine(on, shift=(0.005, 0.0, 0.0))
