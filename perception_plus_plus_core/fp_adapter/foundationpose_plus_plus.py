from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import warnings
import numpy as np

from ..errors import DependencyUnavailable, ModelLoadError, classify_exception
from ..types import FrameBundle, MeshSpec, PoseResult

#: optical 프레임에서 영상 위쪽. 등록 때 대칭축 twist 기준 방향의 기본값(symmetry_ref_up 으로 월드 위쪽을 넣을 수 있다)
_IMAGE_UP = np.array([0.0, -1.0, 0.0])
#: initialize 때 메시 bbox 중심이 대칭축에서 이만큼(m) 넘게 벗어나면 경고 — twist 고정이 위치를 끌 수 있다
_AXIS_OFFSET_WARN_M = 0.002


def _unit(v, name: str) -> np.ndarray:
    v = np.asarray(v, float)
    if v.shape != (3,) or not np.all(np.isfinite(v)) or np.linalg.norm(v) < 1e-9:
        raise ValueError(f"{name} 는 유한한 0 아닌 3-벡터여야 한다: {v!r}")
    return v / np.linalg.norm(v)


def _perpendicular(u: np.ndarray) -> np.ndarray:
    p = np.cross(u, [1.0, 0.0, 0.0])
    if np.linalg.norm(p) < 1e-6:
        p = np.cross(u, [0.0, 1.0, 0.0])
    return p / np.linalg.norm(p)


def _flip180(a: np.ndarray) -> np.ndarray:
    """로컬 축 a 에 수직인 축 둘레 180° (a → -a)."""
    p = _perpendicular(a)
    return 2.0 * np.outer(p, p) - np.eye(3)


def _min_rotation(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """단위 벡터 u 를 v 로 보내는 최소 회전(3x3, SVD 로 직교화). 정반대면 u 에 수직인 축 둘레 180°."""
    c = float(np.dot(u, v))
    if c < -1.0 + 1e-9:
        return _flip180(u)
    w = np.cross(u, v)
    k = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    left, _, right = np.linalg.svd(np.eye(3) + k + k @ k / (1.0 + c))
    return left @ right


def symmetry_tfs(axis, flip: bool = False, step_deg: float = 10.0) -> np.ndarray:
    """FoundationPose symmetry_tfs(N,4,4): 메시 `axis` 둘레 step_deg 간격 회전, flip 이면 축에 수직인 축 둘레 180° 를 곱한 것까지."""
    a = _unit(axis, "symmetry_axis")
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    rots = [np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * k @ k
            for t in np.deg2rad(np.arange(0.0, 360.0, step_deg))]
    if flip:
        rots += [r @ _flip180(a) for r in rots]
    tfs = np.tile(np.eye(4), (len(rots), 1, 1))
    tfs[:, :3, :3] = rots
    return tfs


def canonical_rotation(rotation: np.ndarray, axis, flip: bool = False, ref_up=_IMAGE_UP) -> np.ndarray:
    """등록 때 쓰는 기준 twist: 축 방향(rotation @ axis)만 남기고, twist 는 '축이 ref_up 을 향한 기준 자세'에서 최소 회전으로
    옮긴 값으로 정한다. flip 이면 축을 ref_up 반구로 뒤집는다. 축이 -ref_up 근처면 불연속이라 추적 중에는 쓰지 않는다
    (continue_rotation). ref_up 을 월드 위쪽으로 주면 서 있는 물체의 등록 자세는 특이점과 멀다."""
    a, up = _unit(axis, "symmetry_axis"), _unit(ref_up, "symmetry_ref_up")
    r = np.asarray(rotation, float)
    if flip and np.dot(r @ a, up) < 0.0:
        r = r @ _flip180(a)
    return _min_rotation(up, r @ a) @ _min_rotation(a, up)


def continue_rotation(previous: np.ndarray, rotation: np.ndarray, axis, flip: bool = False) -> np.ndarray:
    """추적 중 twist 고정: 이전 프레임의 고정 회전을 새 축 방향으로 최소 회전해 옮긴다(축 둘레 회전 0, 특이점 없음).
    flip 이면 새 축의 부호를 이전 축 쪽으로 고른다 — 반구를 다시 정하지 않으니 축이 수평이어도 뒤집혀 오가지 않는다."""
    a = _unit(axis, "symmetry_axis")
    b_prev, b = previous @ a, np.asarray(rotation, float) @ a
    if flip and np.dot(b, b_prev) < 0.0:
        b = -b
    return _min_rotation(b_prev, b) @ previous


def _symmetry_settings(axis, flip, step_deg, ref_up) -> tuple | None:
    """(단위 축, flip, step, 단위 ref_up) 또는 None(끔). 입력을 검증한다."""
    if axis is None:
        return None
    axis = np.asarray(axis, float)
    if axis.shape == (3,) and np.all(np.isfinite(axis)) and not np.any(axis):
        return None
    step = float(step_deg)
    if not 0.0 < step <= 360.0 or abs(360.0 / step - round(360.0 / step)) > 1e-6:
        raise ValueError(f"symmetry_step_deg 는 360 을 나누는 양수여야 한다: {step_deg!r}")
    return (_unit(axis, "symmetry_axis"), bool(flip), step, _unit(ref_up, "symmetry_ref_up"))


class FoundationPosePlusPlusAdapter:
    """Frame API around FP++.

    An engine can be injected for tests. Otherwise the upstream implementation
    is loaded lazily on first initialization, keeping CPU tools importable.
    """

    def __init__(self, upstream_root: str | Path = "external/foundationpose_plus_plus",
                 model_root: str | Path = "models", engine: Any | None = None,
                 estimate_iterations: int = 10,
                 track_iterations: int = 3, kalman_noise: float = 0.05,
                 symmetry_axis=None, symmetry_flip: bool = False,
                 symmetry_step_deg: float = 10.0, symmetry_ref_up=_IMAGE_UP) -> None:
        """symmetry_axis(메시 프레임, sim2real objects.yaml 과 같은 키)를 주면 회전 대칭 물체로 다룬다(기본 끔, 0벡터도 끔):
        등록 가설을 대칭으로 묶고, 등록 때 canonical_rotation(ref_up 기준), 추적 중엔 continue_rotation 으로 추적기 내부
        자세의 축 둘레 twist 를 고정한다. 축은 메시 bbox 중심을 지난다고 가정한다(아니면 initialize 가 경고).
        symmetry_ref_up = optical 프레임 위쪽(기본 영상 위쪽, 월드 위쪽을 넣을 수 있다)."""
        self.symmetry = _symmetry_settings(symmetry_axis, symmetry_flip, symmetry_step_deg, symmetry_ref_up)
        if engine is not None and self.symmetry is not None:
            warnings.warn("engine 이 주입돼 대칭 옵션은 쓰이지 않는다", stacklevel=2)
        self.upstream_root = Path(upstream_root)
        self.model_root = Path(model_root)
        self.engine = engine
        self.estimate_iterations = estimate_iterations
        self.track_iterations = track_iterations
        self.kalman_noise = kalman_noise

    def _ensure_engine(self) -> Any:
        if self.engine is None:
            self.engine = _UpstreamEngine(
                self.upstream_root, self.model_root, self.estimate_iterations,
                self.track_iterations, self.kalman_noise, self.symmetry)
        return self.engine

    @staticmethod
    def _result(value: Any, timestamp_ns: int) -> PoseResult:
        pose, mask = value
        if hasattr(pose, "detach"):
            pose = pose.detach().cpu().numpy()
        return PoseResult(np.asarray(pose).reshape(4, 4), np.asarray(mask).astype(bool),
                          timestamp_ns)

    def initialize(self, frame: FrameBundle, mask: np.ndarray, mesh: MeshSpec) -> PoseResult:
        try:
            value = self._ensure_engine().initialize(
                frame.rgb, frame.depth, mask, frame.intrinsics, mesh)
            return self._result(value, frame.timestamp_ns)
        except Exception as error:
            import traceback
            print("[fp_adapter] initialize failed:", repr(error), file=sys.stderr, flush=True)
            traceback.print_exc()
            raise classify_exception(error) from error

    def track(self, frame: FrameBundle) -> PoseResult:
        try:
            value = self._ensure_engine().track(frame.rgb, frame.depth, frame.intrinsics)
            return self._result(value, frame.timestamp_ns)
        except Exception as error:
            raise classify_exception(error) from error

    def reset(self) -> None:
        # ★엔진을 버리지 않는다(2026-09-03). 버리면 다음 initialize 가 FoundationPose +
        #   RasterizeCudaContext 를 다시 만들다 실패해 재등록마다 PERCEPTIONERROR 가 났다.
        #   추적 상태(칼만·마스크)만 비우고 모델·CUDA 컨텍스트는 재사용한다.
        if self.engine is not None:
            self.engine.reset()


class _UpstreamEngine:
    def __init__(self, root: Path, model_root: Path, estimate_iterations: int,
                 track_iterations: int, kalman_noise: float, symmetry=None) -> None:
        if not root.is_dir():
            raise ModelLoadError(f"FP++ upstream directory is missing: {root}")
        self._link_models(root, model_root)
        for path in (root, root / "src", root / "FoundationPose", root / "Cutie"):
            if str(path.resolve()) not in sys.path:
                sys.path.insert(0, str(path.resolve()))
        try:
            import torch
            import trimesh
            from FoundationPose.estimater import (
                FoundationPose, PoseRefinePredictor, ScorePredictor, dr,
            )
            from VOT import Cutie
            from utils.kalman_filter_6d import KalmanFilter6D
            from obj_pose_track import (
                get_6d_pose_arr_from_mat, get_mat_from_6d_pose_arr,
                get_pose_xy_from_image_point,
            )
        except ImportError as error:
            raise DependencyUnavailable(f"FP++ dependency unavailable: {error}") from error
        self.torch, self.trimesh = torch, trimesh
        self.FoundationPose, self.Refiner = FoundationPose, PoseRefinePredictor
        self.Scorer, self.dr, self.Cutie = ScorePredictor, dr, Cutie
        self.Kalman = KalmanFilter6D
        self.get_pose_array = get_6d_pose_arr_from_mat
        self.get_pose_matrix = get_mat_from_6d_pose_arr
        self.get_pose_xy = get_pose_xy_from_image_point
        self.est_iter, self.track_iter, self.noise = (
            estimate_iterations, track_iterations, kalman_noise)
        self.estimator = self.cutie = self.kalman = None
        self.kf_mean = self.kf_covariance = None
        self.mask: np.ndarray | None = None
        self.symmetry = symmetry
        # 끔이면 upstream 에 symmetry_tfs 인자를 아예 넘기지 않는다(기존 호출과 같게)
        self.symmetry_kwargs = {} if symmetry is None else {
            "symmetry_tfs": symmetry_tfs(symmetry[0], symmetry[1], symmetry[2])}
        self.fixed_rotation: np.ndarray | None = None   # 직전 프레임의 twist 고정 회전(continue_rotation 기준)

    def _fix_twist(self):
        """estimator.pose_last(중심 메시 프레임)의 축 둘레 twist 를 고정하고 메시 원점 기준 pose 를 돌려준다.
        등록 직후(fixed_rotation 없음)는 ref_up 기준, 추적 중엔 직전 프레임에서 이어 간다."""
        axis, flip, _, ref_up = self.symmetry
        with self.torch.no_grad():
            fixed = self.estimator.pose_last.clone()
            m = fixed.view(-1, 4, 4)[0]
            current = m[:3, :3].double().cpu().numpy()
            rotation = (canonical_rotation(current, axis, flip, ref_up) if self.fixed_rotation is None
                        else continue_rotation(self.fixed_rotation, current, axis, flip))
            self.fixed_rotation = rotation
            m[:3, :3] = self.torch.as_tensor(rotation, dtype=m.dtype, device=m.device)
            self.estimator.pose_last = fixed
            return (m @ self.estimator.get_tf_to_centered_mesh()).cpu().numpy()

    @staticmethod
    def _link_models(root: Path, model_root: Path) -> None:
        mappings = {
            model_root / "foundationpose": root / "FoundationPose" / "weights",
            # ★2026-09-07: Cutie 다운로더는 cutie/utils/../../weights = **Cutie/weights** 를 본다.
            #   여기에 Cutie/cutie/weights 로 걸어두면 한 단계 깊어 못 찾고, 없다고 판단해
            #   GitHub 에서 받으려다 컨테이너에 DNS 가 없어 죽는다. 그러면 estimator 만 만들어진
            #   반쪽 엔진이 남아 이후 모든 initialize 가 cutie=None 으로 실패한다.
            model_root / "cutie": root / "Cutie" / "weights",
        }
        for source_root, target_root in mappings.items():
            if not source_root.is_dir():
                continue
            for source in source_root.rglob("*"):
                if not source.is_file():
                    continue
                target = target_root / source.relative_to(source_root)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.symlink_to(source.resolve())

    def _load_mesh(self, mesh_spec: MeshSpec) -> Any:
        mesh = self.trimesh.load(str(mesh_spec.path))
        if isinstance(mesh, self.trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        mesh.apply_scale(mesh_spec.scale_to_meters)
        return mesh

    def initialize(self, rgb, depth, mask, intrinsics, mesh_spec):
        mesh = self._load_mesh(mesh_spec)
        if self.symmetry is not None:
            # upstream 은 bbox 중심을 원점으로 옮긴 프레임에서 돌리므로 대칭축이 그 중심을 지나야 twist 고정이 위치를 안 끈다
            axis = self.symmetry[0]
            center = (mesh.vertices.max(axis=0) + mesh.vertices.min(axis=0)) / 2.0
            offset = float(np.linalg.norm(center - np.dot(center, axis) * axis))
            if offset > _AXIS_OFFSET_WARN_M:
                warnings.warn(f"{mesh_spec.path}: bbox 중심이 대칭축에서 {offset * 1e3:.1f} mm 벗어남", stacklevel=2)
        # ★cutie 는 estimator 와 **따로** 확인한다(2026-09-07). 예전엔 첫 initialize 에서만
        #   만들어서, Cutie() 가 한 번 실패하면 estimator 만 남은 반쪽 엔진이 영구히 남았다.
        if self.cutie is None:
            self.cutie = self.Cutie()
        if self.estimator is None:
            self.estimator = self.FoundationPose(
                model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                **self.symmetry_kwargs,
                scorer=self.Scorer(), refiner=self.Refiner(),
                glctx=self.dr.RasterizeCudaContext())
        else:
            # 재등록(LOST 복구): FoundationPose/RasterizeCudaContext 를 다시 만들면
            # 프로세스가 즉사한다(CUDA 이중 컨텍스트, 2026-09-02 재현). 기존 모델을
            # 재사용하고 메시·추적 상태만 리셋한다.
            self.estimator.reset_object(model_pts=mesh.vertices,
                                        model_normals=mesh.vertex_normals, mesh=mesh,
                                        **self.symmetry_kwargs)
        self.kalman = self.Kalman(self.noise)
        self.mask = np.asarray(mask).astype(bool)
        pose = self.estimator.register(K=intrinsics.matrix, rgb=rgb, depth=depth,
                                       ob_mask=self.mask.astype(np.uint8) * 255,
                                       iteration=self.est_iter)
        if self.symmetry is not None:
            self.fixed_rotation = None   # 재등록이면 기준 방향으로 다시 정한다
            pose = self._fix_twist()
        self.cutie.initialize(rgb, {"mask": self.mask.astype(np.uint8)})
        self.kf_mean, self.kf_covariance = self.kalman.initiate(
            self.get_pose_array(pose))
        return pose, self.mask

    def track(self, rgb, depth, intrinsics):
        if self.estimator is None:
            raise RuntimeError("adapter is not initialized")
        from torchvision.transforms.functional import to_tensor
        with self.torch.no_grad():
            probability = self.cutie.cutie_processor.step(to_tensor(rgb).cuda().float())
            cutie_mask = self.cutie.cutie_processor.output_prob_to_mask(
                probability, segment_threshold=self.cutie.cutie_seg_threshold)
            self.mask = cutie_mask.detach().cpu().numpy().astype(bool)
        rows, cols = np.any(self.mask, axis=1), np.any(self.mask, axis=0)
        if np.any(rows) and np.any(cols):
            y0, y1 = np.where(rows)[0][[0, -1]]
            x0, x1 = np.where(cols)[0][[0, -1]]
            center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
            self.kf_mean, self.kf_covariance = self.kalman.update(
                self.kf_mean, self.kf_covariance,
                self.get_pose_array(self.estimator.pose_last))
            measurement_xy = np.asarray(self.get_pose_xy(
                self.estimator.pose_last, intrinsics.matrix, center_x, center_y))
            self.kf_mean, self.kf_covariance = self.kalman.update_from_xy(
                self.kf_mean, self.kf_covariance, measurement_xy)
            predicted = self.get_pose_matrix(self.kf_mean[:6])
            self.estimator.pose_last = self.torch.from_numpy(predicted).unsqueeze(0).to(
                self.estimator.pose_last.device)
        pose = self.estimator.track_one(rgb=rgb, depth=depth, K=intrinsics.matrix,
                                        iteration=self.track_iter)
        if self.symmetry is not None:
            pose = self._fix_twist()   # 다음 프레임 칼만·refiner 가 twist 흐름을 이어받지 않게 내부 상태에서 끊는다
        self.kf_mean, self.kf_covariance = self.kalman.predict(
            self.kf_mean, self.kf_covariance)
        return pose, self.mask

    def reset(self):
        # estimator·cutie 는 유지(재등록 시 reset_object + cutie.initialize 로 재사용).
        self.kalman = None
        self.kf_mean = self.kf_covariance = self.mask = None
        self.fixed_rotation = None
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
