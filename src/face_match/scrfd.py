"""Self-contained SCRFD ONNX face detector and 5-point ArcFace affine aligner."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from face_match.schemas import BoundingBox

# Standard 5-point facial landmark template for 112x112 ArcFace inputs
# (left eye, right eye, nose tip, left mouth corner, right mouth corner).
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class RawDetection:
    """Bounding box, confidence score, and 5-point facial landmarks in pixel coords."""

    box: BoundingBox
    confidence: float
    landmarks: np.ndarray  # shape (5, 2), float32


def align_face_112(bgr_image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Warp `bgr_image` to a 112x112 aligned face crop via 5-point similarity transform."""
    matrix, _ = cv2.estimateAffinePartial2D(
        landmarks.astype(np.float32),
        ARCFACE_TEMPLATE_112,
        method=cv2.LMEDS,
    )
    if matrix is None:
        # Fallback to direct resize if landmarks are degenerate.
        return cv2.resize(bgr_image, (112, 112), interpolation=cv2.INTER_LINEAR)
    return cv2.warpAffine(
        bgr_image,
        matrix,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderValue=0.0,
    )


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy Non-Maximum Suppression returning indices of kept detections."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    return keep


class SCRFDDetector:
    """SCRFD-10G ONNX detector returning bounding boxes and 5-point landmarks."""

    _STRIDES = (8, 16, 32)
    _NUM_ANCHORS = 2

    def __init__(
        self,
        model_path: Path,
        providers: list[str],
        input_size: int = 640,
        nms_threshold: float = 0.40,
    ) -> None:
        self._session = ort.InferenceSession(str(model_path), providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        self._input_size = input_size
        self._nms_threshold = nms_threshold
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached

        grid_y, grid_x = np.mgrid[:height, :width]
        centers = np.stack([grid_x, grid_y], axis=-1).astype(np.float32) * stride
        centers = centers.reshape(-1, 2)
        centers = np.repeat(centers, self._NUM_ANCHORS, axis=0)
        self._anchor_cache[key] = centers
        return centers

    def detect(self, bgr_image: np.ndarray, min_confidence: float = 0.50) -> list[RawDetection]:
        """Detect faces in a BGR image and return detections sorted by confidence."""
        orig_h, orig_w = bgr_image.shape[:2]
        size = self._input_size

        # Letterbox resize into top-left of a square canvas while preserving aspect ratio.
        scale = min(size / float(orig_w), size / float(orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized

        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 128.0,
            size=(size, size),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        outputs = self._session.run(None, {self._input_name: blob})

        # SCRFD with 3 FPN strides + keypoints emits 9 tensors:
        # [scores_8, scores_16, scores_32, bboxes_8, bboxes_16, bboxes_32, kps_8, kps_16, kps_32].
        fmc = len(self._STRIDES)
        all_scores: list[np.ndarray] = []
        all_boxes: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []

        for idx, stride in enumerate(self._STRIDES):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outputs[idx + fmc * 2].reshape(-1, 10) * stride

            keep_mask = scores >= min_confidence
            if not np.any(keep_mask):
                continue

            centers = self._anchor_centers(size // stride, size // stride, stride)
            pos_centers = centers[keep_mask]
            pos_scores = scores[keep_mask]
            pos_bbox = bbox_preds[keep_mask]
            pos_kps = kps_preds[keep_mask]

            decoded_boxes = np.stack(
                [
                    pos_centers[:, 0] - pos_bbox[:, 0],
                    pos_centers[:, 1] - pos_bbox[:, 1],
                    pos_centers[:, 0] + pos_bbox[:, 2],
                    pos_centers[:, 1] + pos_bbox[:, 3],
                ],
                axis=-1,
            )

            decoded_kps = np.empty((pos_kps.shape[0], 5, 2), dtype=np.float32)
            for pt in range(5):
                decoded_kps[:, pt, 0] = pos_centers[:, 0] + pos_kps[:, pt * 2]
                decoded_kps[:, pt, 1] = pos_centers[:, 1] + pos_kps[:, pt * 2 + 1]

            all_scores.append(pos_scores)
            all_boxes.append(decoded_boxes)
            all_kps.append(decoded_kps)

        if not all_scores:
            return []

        scores_cat = np.concatenate(all_scores, axis=0)
        boxes_cat = np.concatenate(all_boxes, axis=0) / scale
        kps_cat = np.concatenate(all_kps, axis=0) / scale

        keep_indices = _nms(boxes_cat, scores_cat, self._nms_threshold)
        detections: list[RawDetection] = []
        for i in keep_indices:
            b = boxes_cat[i]
            box = BoundingBox(
                x1=float(np.clip(b[0], 0.0, orig_w)),
                y1=float(np.clip(b[1], 0.0, orig_h)),
                x2=float(np.clip(b[2], 0.0, orig_w)),
                y2=float(np.clip(b[3], 0.0, orig_h)),
            )
            detections.append(
                RawDetection(
                    box=box,
                    confidence=float(np.clip(scores_cat[i], 0.0, 1.0)),
                    landmarks=kps_cat[i],
                )
            )
        return detections
