"""Extract per-frame hand parameters from images with HaMeR.

The default invocation processes ``data/ep1`` and writes one compressed NPZ
file per detected right hand, plus a full-frame HaMeR mesh visualization.  Use
``--only-2d`` when an external depth image will provide the depth and only
image-space right-hand landmarks are needed; its visualization contains the
detector keypoints and bounding box instead of a MANO mesh.

Coordinate conventions
----------------------
* ``landmarks_2d`` is in a 224 x 224 *unflipped* hand crop.
* ``landmarks_3d`` and ``mesh_vertices`` are wrist-centred MANO coordinates in
  metres. ``t`` is the wrist position and translates those local coordinates
  into the full-image camera frame.
* Camera axes follow HaMeR/OpenCV: +x right, +y down, +z away from the camera.
* Left-hand detections are intentionally ignored.

The metric scale of ``t`` depends on the focal length. By default the script
uses the geometric mean of ``fx`` and ``fy`` from the calibrated camera;
``--focal-length`` overrides that scalar conversion. In either case ``t`` is
model-estimated and should not replace a depth-sensor measurement.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from hamer.configs import CACHE_DIR_HAMER
from hamer.datasets.utils import expand_to_aspect_ratio
from hamer.datasets.vitdet_dataset import ViTDetDataset
from hamer.models import DEFAULT_CHECKPOINT, download_models, load_hamer
from hamer.utils import recursive_to
from hamer.utils.renderer import Renderer
from vitpose_model import ViTPoseModel


IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)
DEFAULT_CALIB = Path("/home/lzx/FoundationStereo/assets/ep1/calib.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract HaMeR parameters from all frames in a directory."
    )
    parser.add_argument("--input", type=Path, default=Path("data/ep1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/pred/ep1"))
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rescale-factor", type=float, default=2.0)
    parser.add_argument("--det-threshold", type=float, default=0.5)
    parser.add_argument("--keypoint-threshold", type=float, default=0.5)
    parser.add_argument(
        "--focal-length",
        type=float,
        default=None,
        help=(
            "Scalar full-image focal length in pixels used for translation "
            "and rendering. If omitted, use sqrt(fx*fy) from --calib."
        ),
    )
    parser.add_argument(
        "--calib",
        type=Path,
        default=DEFAULT_CALIB,
        help=(
            "Calibration text containing cam0=[fx 0 cx; 0 fy cy; 0 0 1]. "
            "It supplies the real full-image viewing rays and, unless "
            "--focal-length is given, the focal length used for translation."
        ),
    )
    parser.add_argument(
        "--ray-correction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Rotate HaMeR's crop-camera global orientation and local MANO "
            "geometry onto the crop-centre ray of the calibrated full camera "
            "(default: enabled; use --no-ray-correction for legacy output)."
        ),
    )
    parser.add_argument(
        "--only-2d",
        action="store_true",
        help="Save ViTPose 2D hand landmarks only; do not load HaMeR/MANO.",
    )
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="Save the unflipped 224 x 224 crop corresponding to landmarks_2d.",
    )
    parser.add_argument(
        "--save-visualizations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Save one full-frame right-hand prediction visualization per input "
            "frame (default: enabled)."
        ),
    )
    parser.add_argument(
        "--visualization-dir",
        type=Path,
        default=None,
        help="Defaults to <output>/visualization.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not automatically download missing demo checkpoints.",
    )
    return parser.parse_args()


def natural_key(path: Path) -> list[Any]:
    import re

    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def image_paths(folder: Path) -> list[Path]:
    paths = {p for pattern in IMAGE_PATTERNS for p in folder.glob(pattern)}
    return sorted(paths, key=natural_key)


def load_camera_intrinsics(path: Path) -> tuple[np.ndarray, tuple[int, int] | None]:
    """Load rectified cam0 intrinsics and optional image dimensions."""
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^cam0\s*=\s*\[([^\]]+)\]", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Missing cam0=[...] in calibration: {path}")
    values = np.fromstring(match.group(1).replace(";", " "), sep=" ")
    if values.size != 9:
        raise ValueError(f"cam0 in {path} has {values.size} values, expected 9")
    K = values.reshape(3, 3).astype(np.float64)
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError(f"Invalid camera intrinsics in {path}: {K.tolist()}")

    width_match = re.search(r"^width\s*=\s*(\d+)", text, re.MULTILINE)
    height_match = re.search(r"^height\s*=\s*(\d+)", text, re.MULTILINE)
    dimensions = (
        (int(width_match.group(1)), int(height_match.group(1)))
        if width_match is not None and height_match is not None
        else None
    )
    return K, dimensions


def crop_ray_rotation(crop_center: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Return the minimal rotation from crop optical +z to its full-camera ray.

    Both frames use OpenCV axes: +x right, +y down and +z forward.  The
    minimal rotation deliberately adds no arbitrary roll around the ray.
    """
    u, v = np.asarray(crop_center, dtype=np.float64).reshape(2)
    ray = np.linalg.solve(K, np.array([u, v, 1.0], dtype=np.float64))
    ray /= np.linalg.norm(ray)
    optical_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cross = np.cross(optical_axis, ray)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(optical_axis, ray), -1.0, 1.0))
    if sine < 1e-12:
        if cosine > 0:
            return np.eye(3, dtype=np.float64)
        raise ValueError("Crop viewing ray points behind the camera")

    axis = cross / sine
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + sine * skew + (1.0 - cosine) * (skew @ skew)


def cam_crop_to_calibrated_full(
    cam_bbox: torch.Tensor,
    box_center: torch.Tensor,
    box_size: torch.Tensor,
    K: np.ndarray,
    focal_scale: torch.Tensor,
) -> torch.Tensor:
    """Convert HaMeR weak-perspective camera using the calibrated full K.

    ``focal_scale`` controls metric depth, while ``K`` controls the exact
    projection ray. This reduces to HaMeR's ``cam_crop_to_full`` when
    ``fx == fy == focal_scale`` and the principal point is the image centre.
    """
    fx, fy = float(K[0, 0]), float(K[1, 1])
    principal_x, principal_y = float(K[0, 2]), float(K[1, 2])
    effective_box_scale = box_size * cam_bbox[:, 0] + 1e-9
    tz = 2.0 * focal_scale / effective_box_scale
    tx = (focal_scale / fx) * (
        2.0 * (box_center[:, 0] - principal_x) / effective_box_scale
        + cam_bbox[:, 1]
    )
    ty = (focal_scale / fy) * (
        2.0 * (box_center[:, 1] - principal_y) / effective_box_scale
        + cam_bbox[:, 2]
    )
    return torch.stack((tx, ty, tz), dim=-1)


def build_person_detector(threshold: float):
    from detectron2.config import LazyConfig

    import hamer
    from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy

    cfg_path = Path(hamer.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
    cfg = LazyConfig.load(str(cfg_path))
    cfg.train.init_checkpoint = (
        "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
        "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
    )
    for predictor in cfg.model.roi_heads.box_predictors:
        predictor.test_score_thresh = threshold
    return DefaultPredictor_Lazy(cfg)


def detect_hands(
    image_bgr: np.ndarray,
    person_detector,
    pose_detector: ViTPoseModel,
    det_threshold: float,
    keypoint_threshold: float,
) -> list[dict[str, Any]]:
    instances = person_detector(image_bgr)["instances"]
    valid = (instances.pred_classes == 0) & (instances.scores > det_threshold)
    boxes = instances.pred_boxes.tensor[valid].cpu().numpy()
    scores = instances.scores[valid].cpu().numpy()
    if len(boxes) == 0:
        return []

    image_rgb = image_bgr[:, :, ::-1]
    poses = pose_detector.predict_pose(
        image_rgb, [np.concatenate([boxes, scores[:, None]], axis=1)]
    )
    hands: list[dict[str, Any]] = []
    for person_id, pose in enumerate(poses):
        keypoints = pose["keypoints"][-21:]
        confident = keypoints[:, 2] > keypoint_threshold
        if int(confident.sum()) <= 3:
            continue
        xy = keypoints[confident, :2]
        bbox = np.array(
            [xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()],
            dtype=np.float32,
        )
        hands.append(
            {
                "bbox": bbox,
                "is_right": True,
                "person_id": person_id,
                "detector_keypoints": keypoints.astype(np.float32),
            }
        )
    return hands


def square_crop_geometry(
    bbox: np.ndarray, rescale_factor: float, bbox_shape: Any = None
) -> tuple[np.ndarray, float]:
    center = (bbox[2:] + bbox[:2]) / 2.0
    size_xy = rescale_factor * (bbox[2:] - bbox[:2])
    size = float(expand_to_aspect_ratio(size_xy, target_aspect_ratio=bbox_shape).max())
    return center.astype(np.float32), size


def original_to_crop_224(points: np.ndarray, center: np.ndarray, size: float) -> np.ndarray:
    return ((points - center[None]) / size + 0.5) * 224.0


def save_crop(image: np.ndarray, center: np.ndarray, size: float, path: Path) -> None:
    src = np.array(
        [
            [center[0] - size / 2, center[1] - size / 2],
            [center[0] + size / 2, center[1] - size / 2],
            [center[0] - size / 2, center[1] + size / 2],
        ],
        dtype=np.float32,
    )
    dst = np.array([[0, 0], [224, 0], [0, 224]], dtype=np.float32)
    transform = cv2.getAffineTransform(src, dst)
    crop = cv2.warpAffine(image, transform, (224, 224), flags=cv2.INTER_LINEAR)
    cv2.imwrite(str(path), crop)


def rotation_matrix_to_6d(matrix: np.ndarray) -> np.ndarray:
    """Inverse of this repository's rot6d_to_rotmat convention."""
    return matrix[..., :, :2].swapaxes(-1, -2).reshape(*matrix.shape[:-2], 6)


def output_stem(frame: Path, hand_index: int) -> str:
    return f"{frame.stem}_hand{hand_index:02d}_right"


def save_2d_visualization(
    frame: Path,
    image: np.ndarray,
    hands: list[dict[str, Any]],
    output_dir: Path,
    keypoint_threshold: float,
) -> Path:
    visualization = image.copy()
    for hand_index, hand in enumerate(hands):
        x1, y1, x2, y2 = np.rint(hand["bbox"]).astype(int)
        cv2.rectangle(visualization, (x1, y1), (x2, y2), (60, 220, 60), 3)
        keypoints = hand["detector_keypoints"]
        for x, y, confidence in keypoints:
            if confidence > keypoint_threshold:
                cv2.circle(
                    visualization,
                    (int(round(x)), int(round(y))),
                    4,
                    (40, 80, 255),
                    -1,
                    cv2.LINE_AA,
                )
        cv2.putText(
            visualization,
            f"right hand {hand_index}",
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (60, 220, 60),
            2,
            cv2.LINE_AA,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{frame.stem}_right_2d.jpg"
    if not cv2.imwrite(str(path), visualization):
        raise OSError(f"Failed to write visualization: {path}")
    return path


def save_hamer_visualization(
    frame: Path,
    image: np.ndarray,
    vertices: list[np.ndarray],
    translations: list[np.ndarray],
    focal_length: float,
    renderer: Renderer,
    output_dir: Path,
) -> Path:
    height, width = image.shape[:2]
    render_backend = "pyrender"
    try:
        rgba = renderer.render_rgba_multiple(
            vertices,
            cam_t=translations,
            render_res=(width, height),
            is_right=[True] * len(vertices),
            mesh_base_color=LIGHT_BLUE,
            scene_bg_color=(1.0, 1.0, 1.0),
            focal_length=focal_length,
        )
        image_rgb = image[:, :, ::-1].astype(np.float32) / 255.0
        alpha = rgba[:, :, 3:4]
        overlay_rgb = image_rgb * (1.0 - alpha) + rgba[:, :, :3] * alpha
        overlay_bgr = np.clip(
            overlay_rgb[:, :, ::-1] * 255.0, 0, 255
        ).astype(np.uint8)
    except Exception as error:
        # Pyrender needs a valid EGL/OpenGL context. Keep batch extraction
        # useful on headless systems by projecting the exact same MANO mesh.
        render_backend = "opencv_fallback"
        print(
            f"warning: pyrender failed for {frame.name} "
            f"({type(error).__name__}: {error}); using OpenCV mesh overlay"
        )
        overlay_bgr = image.copy()
        fill_layer = image.copy()
        edge_color = (219, 189, 166)  # LIGHT_BLUE converted from RGB to BGR.
        for local_vertices, translation in zip(vertices, translations):
            camera_vertices = local_vertices + translation[None]
            valid_vertices = camera_vertices[:, 2] > 1e-8
            uv = np.full((len(camera_vertices), 2), np.nan, dtype=np.float64)
            uv[valid_vertices, 0] = (
                focal_length * camera_vertices[valid_vertices, 0]
                / camera_vertices[valid_vertices, 2]
                + width / 2.0
            )
            uv[valid_vertices, 1] = (
                focal_length * camera_vertices[valid_vertices, 1]
                / camera_vertices[valid_vertices, 2]
                + height / 2.0
            )
            faces = renderer.faces
            valid_faces = valid_vertices[faces].all(axis=1)
            valid_face_indices = np.flatnonzero(valid_faces)
            # Painter's order gives a readable semi-transparent surface.
            face_depth = camera_vertices[faces[valid_faces], 2].mean(axis=1)
            valid_face_indices = valid_face_indices[np.argsort(face_depth)[::-1]]
            triangles = np.rint(uv[faces[valid_face_indices]]).astype(np.int32)
            sane = (
                (np.abs(triangles[..., 0]) < 4 * width)
                & (np.abs(triangles[..., 1]) < 4 * height)
            ).all(axis=1)
            triangles = triangles[sane]
            for triangle in triangles:
                cv2.fillConvexPoly(fill_layer, triangle, edge_color, cv2.LINE_AA)
            if len(triangles):
                cv2.polylines(
                    overlay_bgr,
                    [triangle for triangle in triangles],
                    isClosed=True,
                    color=(160, 110, 70),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
        overlay_bgr = cv2.addWeighted(fill_layer, 0.38, overlay_bgr, 0.62, 0.0)
    cv2.putText(
        overlay_bgr,
        f"HaMeR right hand x{len(vertices)} [{render_backend}]",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (40, 220, 60),
        2,
        cv2.LINE_AA,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{frame.stem}_right_hamer.jpg"
    if not cv2.imwrite(str(path), overlay_bgr):
        raise OSError(f"Failed to write visualization: {path}")
    return path


def save_2d_only(
    frame: Path,
    image: np.ndarray,
    hands: list[dict[str, Any]],
    output: Path,
    rescale_factor: float,
    save_crops: bool,
) -> list[dict[str, Any]]:
    records = []
    for hand_index, hand in enumerate(hands):
        center, size = square_crop_geometry(hand["bbox"], rescale_factor)
        keypoints = hand["detector_keypoints"]
        landmarks_2d = original_to_crop_224(keypoints[:, :2], center, size)
        stem = output_stem(frame, hand_index)
        npz_path = output / f"{stem}.npz"
        np.savez_compressed(
            npz_path,
            landmarks_2d=landmarks_2d.astype(np.float32),
            landmarks_2d_original=keypoints[:, :2].astype(np.float32),
            landmarks_2d_confidence=keypoints[:, 2].astype(np.float32),
            bbox=hand["bbox"],
            crop_center=center,
            crop_size=np.float32(size),
            is_right=np.bool_(hand["is_right"]),
        )
        if save_crops:
            save_crop(image, center, size, output / f"{stem}_crop224.png")
        records.append(
            {
                "frame": frame.name,
                "hand": hand_index,
                "side": "right",
                "file": npz_path.name,
            }
        )
    return records


def run_full_hamer(
    frame: Path,
    image: np.ndarray,
    hands: list[dict[str, Any]],
    model,
    model_cfg,
    renderer: Renderer,
    device: torch.device,
    args: argparse.Namespace,
    camera_K: np.ndarray,
) -> list[dict[str, Any]]:
    boxes = np.stack([hand["bbox"] for hand in hands])
    rights = np.asarray([hand["is_right"] for hand in hands], dtype=np.float32)
    dataset = ViTDetDataset(
        model_cfg, image, boxes, rights, rescale_factor=args.rescale_factor
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    records = []
    render_vertices: list[np.ndarray] = []
    render_translations: list[np.ndarray] = []
    render_focal_lengths: list[float] = []

    for batch in loader:
        batch = recursive_to(batch, device)
        with torch.inference_mode():
            prediction = model(batch)

        side_sign = 2 * batch["right"] - 1
        pred_cam = prediction["pred_cam"].clone()
        pred_cam[:, 1] *= side_sign
        image_size = batch["img_size"].float()
        if args.focal_length is None:
            calibrated_focal = float(np.sqrt(camera_K[0, 0] * camera_K[1, 1]))
            focal = torch.full_like(image_size[:, 0], calibrated_focal)
            focal_source = "calibration_geometric_mean"
        else:
            focal = torch.full_like(image_size[:, 0], args.focal_length)
            focal_source = "user"
        translations = cam_crop_to_calibrated_full(
            pred_cam,
            batch["box_center"].float(),
            batch["box_size"].float(),
            camera_K,
            focal,
        )

        batch_count = batch["img"].shape[0]
        for n in range(batch_count):
            hand_index = int(batch["personid"][n].item())
            hand = hands[hand_index]
            orient = prediction["pred_mano_params"]["global_orient"][n, 0].detach().cpu().numpy()
            pose = prediction["pred_mano_params"]["hand_pose"][n].detach().cpu().numpy()
            shape = prediction["pred_mano_params"]["betas"][n].detach().cpu().numpy()
            landmarks_3d = prediction["pred_keypoints_3d"][n].detach().cpu().numpy()
            vertices = prediction["pred_vertices"][n].detach().cpu().numpy()
            landmarks_norm = prediction["pred_keypoints_2d"][n].detach().cpu().numpy()

            mano_camera_translation = translations[n].detach().cpu().numpy()
            # Make the exported transform an exact wrist transform even if a
            # particular MANO model has a small non-zero shaped root offset.
            wrist_offset = landmarks_3d[0].copy()
            landmarks_3d = landmarks_3d - wrist_offset[None]
            vertices = vertices - wrist_offset[None]
            center = batch["box_center"][n].detach().cpu().numpy()
            size = float(batch["box_size"][n].item())
            ray_rotation = crop_ray_rotation(center, camera_K)
            ray_angle_deg = float(
                np.rad2deg(
                    np.arccos(np.clip(ray_rotation[2, 2], -1.0, 1.0))
                )
            )
            raw_orient = orient.copy()
            if args.ray_correction:
                orient = ray_rotation @ orient
                landmarks_3d = landmarks_3d @ ray_rotation.T
                vertices = vertices @ ray_rotation.T
                t = mano_camera_translation + wrist_offset @ ray_rotation.T
            else:
                ray_rotation = np.eye(3, dtype=np.float64)
                ray_angle_deg = 0.0
                t = mano_camera_translation + wrist_offset
            landmarks_2d = (landmarks_norm + 0.5) * 224.0
            landmarks_original = landmarks_norm * size + center

            stem = output_stem(frame, hand_index)
            npz_path = args.output / f"{stem}.npz"
            np.savez_compressed(
                npz_path,
                t=t.astype(np.float32),
                R_6d=rotation_matrix_to_6d(orient).astype(np.float32),
                R_6d_crop_camera=rotation_matrix_to_6d(raw_orient).astype(np.float32),
                crop_to_full_rotation=ray_rotation.astype(np.float32),
                crop_to_full_angle_deg=np.float32(ray_angle_deg),
                pose_6d=rotation_matrix_to_6d(pose).astype(np.float32),
                shape=shape.astype(np.float32),
                landmarks_3d=landmarks_3d.astype(np.float32),
                landmarks_2d=landmarks_2d.astype(np.float32),
                mesh_vertices=vertices.astype(np.float32),
                landmarks_3d_camera=(landmarks_3d + t[None]).astype(np.float32),
                mesh_vertices_camera=(vertices + t[None]).astype(np.float32),
                mano_camera_translation=mano_camera_translation.astype(np.float32),
                landmarks_2d_original=landmarks_original.astype(np.float32),
                detector_landmarks_2d_original=hand["detector_keypoints"][:, :2],
                detector_landmarks_confidence=hand["detector_keypoints"][:, 2],
                bbox=hand["bbox"],
                crop_center=center.astype(np.float32),
                crop_size=np.float32(size),
                focal_length_px=np.float32(focal[n].item()),
                K=camera_K.astype(np.float32),
                ray_correction_applied=np.bool_(args.ray_correction),
                is_right=np.bool_(True),
            )
            render_vertices.append(vertices.astype(np.float32))
            render_translations.append(t.astype(np.float32))
            render_focal_lengths.append(float(focal[n].item()))
            if args.save_crops:
                save_crop(image, center, size, args.output / f"{stem}_crop224.png")
            records.append(
                {
                    "frame": frame.name,
                    "hand": hand_index,
                    "side": "right",
                    "file": npz_path.name,
                    "focal_length_source": focal_source,
                    "ray_correction_applied": args.ray_correction,
                    "crop_to_full_angle_deg": ray_angle_deg,
                }
            )
    if args.save_visualizations and render_vertices:
        if not np.allclose(render_focal_lengths, render_focal_lengths[0]):
            raise ValueError("A single frame unexpectedly produced multiple focal lengths")
        visualization_path = save_hamer_visualization(
            frame,
            image,
            render_vertices,
            render_translations,
            render_focal_lengths[0],
            renderer,
            args.visualization_dir,
        )
        for record in records:
            record["visualization"] = visualization_path.name
    return records


def main() -> None:
    args = parse_args()
    camera_K, calibrated_size = load_camera_intrinsics(args.calib)
    frames = image_paths(args.input)
    if not frames:
        raise FileNotFoundError(f"No images found in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    args.visualization_dir = args.visualization_dir or args.output / "visualization"
    stale_left = sorted(args.output.glob("*_hand*_left.npz"))
    if stale_left:
        print(
            f"warning: {len(stale_left)} stale left-hand NPZ file(s) already exist "
            f"in {args.output}; this right-only run will not overwrite or delete them"
        )
    if not args.no_download:
        download_models(CACHE_DIR_HAMER)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}; frames={len(frames)}; mode={'2d' if args.only_2d else 'full'}")
    person_detector = build_person_detector(args.det_threshold)
    pose_detector = ViTPoseModel(device)

    model = model_cfg = renderer = None
    if not args.only_2d:
        model, model_cfg = load_hamer(args.checkpoint)
        model = model.to(device).eval()
        renderer = Renderer(model_cfg, faces=model.mano.faces)

    manifest: dict[str, Any] = {
        "input": str(args.input),
        "mode": "2d_only" if args.only_2d else "full_hamer",
        "hand_side": "right_only",
        "visualization_dir": (
            str(args.visualization_dir) if args.save_visualizations else None
        ),
        "landmark_crop_size": 224,
        "coordinate_system": "+x right, +y down, +z away from camera",
        "camera_intrinsics": camera_K.tolist(),
        "calibration": str(args.calib),
        "ray_correction_applied": bool(args.ray_correction and not args.only_2d),
        "field_shapes": (
            {"landmarks_2d": [21, 2]}
            if args.only_2d
            else {
                "t": [3],
                "R_6d": [6],
                "R_6d_crop_camera": [6],
                "crop_to_full_rotation": [3, 3],
                "pose_6d": [15, 6],
                "shape": [10],
                "landmarks_3d": [21, 3],
                "landmarks_2d": [21, 2],
                "mesh_vertices": [778, 3],
                "K": [3, 3],
            }
        ),
        "t_note": (
            "t is the camera-frame wrist position in metres. Its depth is "
            "model-estimated and depends on focal length; use external depth "
            "when metric accuracy is required."
            if not args.only_2d
            else None
        ),
        "orientation_note": (
            "R_6d and wrist-centred geometry are rotated from HaMeR's virtual "
            "crop camera onto the calibrated full-camera crop-centre ray. "
            "R_6d_crop_camera preserves the uncorrected network orientation."
            if not args.only_2d and args.ray_correction
            else None
        ),
        "records": [],
        "frames_without_hands": [],
    }
    for frame_index, frame in enumerate(frames, start=1):
        image = cv2.imread(str(frame), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[{frame_index}/{len(frames)}] unreadable: {frame}")
            manifest["frames_without_hands"].append(frame.name)
            continue
        height, width = image.shape[:2]
        if calibrated_size is not None and (width, height) != calibrated_size:
            raise ValueError(
                f"Image/calibration size mismatch: {frame} is {width}x{height}, "
                f"but {args.calib} declares {calibrated_size[0]}x{calibrated_size[1]}"
            )
        hands = detect_hands(
            image,
            person_detector,
            pose_detector,
            args.det_threshold,
            args.keypoint_threshold,
        )
        print(f"[{frame_index}/{len(frames)}] {frame.name}: {len(hands)} hand(s)")
        if not hands:
            manifest["frames_without_hands"].append(frame.name)
            continue
        if args.only_2d:
            records = save_2d_only(
                frame,
                image,
                hands,
                args.output,
                args.rescale_factor,
                args.save_crops,
            )
            if args.save_visualizations:
                visualization_path = save_2d_visualization(
                    frame,
                    image,
                    hands,
                    args.visualization_dir,
                    args.keypoint_threshold,
                )
                for record in records:
                    record["visualization"] = visualization_path.name
        else:
            records = run_full_hamer(
                frame, image, hands, model, model_cfg, renderer, device, args, camera_K
            )
        manifest["records"].extend(records)

    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {len(manifest['records'])} hand result(s) to {args.output}")


if __name__ == "__main__":
    main()
