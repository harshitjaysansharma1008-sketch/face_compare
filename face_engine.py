"""CPU-only face detection and recognition backend."""
from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
from insightface.app.common import Face
from insightface.model_zoo import get_model
from PIL import Image, ImageOps, UnidentifiedImageError

CPU_PROVIDER = ["CPUExecutionProvider"]

class FaceEngineError(RuntimeError): pass
class ImageDecodeError(FaceEngineError): pass
class NoFaceDetectedError(FaceEngineError): pass

@dataclass(frozen=True)
class FaceResult:
    embedding: np.ndarray
    face_count: int
    bounding_box: tuple[int, int, int, int]
    detection_preview_rgb: np.ndarray
    face_crop_rgb: np.ndarray
    inference_size: tuple[int, int]
    was_resized: bool

class FaceEngine:
    """Load exact local InsightFace ONNX files with CPUExecutionProvider only."""
    def __init__(self, model_dir: Path, detection_size=(640, 640), max_image_dimension=2400):
        self.max_image_dimension = max_image_dimension
        model_dir = Path(model_dir).resolve()
        paths = {"detection": model_dir / "det_10g.onnx", "recognition": model_dir / "w600k_r50.onnx"}
        missing = [p for p in paths.values() if not p.is_file()]
        if missing: raise FaceEngineError("Required local model file(s) missing:\n" + "\n".join(map(str, missing)))
        try:
            # Direct paths avoid FaceAnalysis model discovery and downloads.
            self.detector = get_model(str(paths["detection"]), providers=CPU_PROVIDER)
            self.recognizer = get_model(str(paths["recognition"]), providers=CPU_PROVIDER)
            if self.detector is None or self.recognizer is None: raise RuntimeError("Unrecognized ONNX model.")
            self.detector.prepare(ctx_id=-1, input_size=detection_size, det_thresh=0.5)
            self.recognizer.prepare(ctx_id=-1)
            for name, model in (("detection", self.detector), ("recognition", self.recognizer)):
                active = model.session.get_providers()
                if active != CPU_PROVIDER: raise FaceEngineError(f"{name} model is not CPU-only. Active providers: {active}")
        except FaceEngineError: raise
        except Exception as exc: raise FaceEngineError(f"Unable to initialize local face models: {exc}") from exc

    def extract_face(self, data: bytes) -> FaceResult:
        bgr = self._decode(data)
        bgr, resized = self._resize(bgr)
        try: bboxes, keypoints = self.detector.detect(bgr, max_num=0, metric="default")
        except Exception as exc: raise FaceEngineError(f"Face detection failed: {exc}") from exc
        if bboxes is None or len(bboxes) == 0: raise NoFaceDetectedError("No face could be detected.")
        areas = np.maximum(0, bboxes[:, 2]-bboxes[:, 0]) * np.maximum(0, bboxes[:, 3]-bboxes[:, 1])
        i = int(np.argmax(areas)); bbox = bboxes[i]
        face = Face(bbox=bbox, kps=keypoints[i] if keypoints is not None else None, det_score=float(bbox[4]))
        try:
            self.recognizer.get(bgr, face)
            embedding = np.asarray(face.embedding, dtype=np.float32).reshape(-1)
        except Exception as exc: raise FaceEngineError(f"Embedding extraction failed: {exc}") from exc
        norm = float(np.linalg.norm(embedding))
        if embedding.size != 512 or not np.all(np.isfinite(embedding)) or norm <= 1e-12: raise FaceEngineError("Recognition model returned an invalid embedding.")
        h, w = bgr.shape[:2]
        x1, y1 = int(np.clip(np.floor(bbox[0]), 0, w-1)), int(np.clip(np.floor(bbox[1]), 0, h-1))
        x2, y2 = int(np.clip(np.ceil(bbox[2]), x1+1, w)), int(np.clip(np.ceil(bbox[3]), y1+1, h))
        preview = bgr.copy(); cv2.rectangle(preview, (x1,y1), (x2,y2), (37,211,102), max(2, round(max(h,w)/400)))
        return FaceResult(embedding/norm, len(bboxes), (x1,y1,x2,y2), cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), cv2.cvtColor(bgr[y1:y2,x1:x2], cv2.COLOR_BGR2RGB), (w,h), resized)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float: return float(np.clip(np.dot(a,b), -1.0, 1.0))

    @staticmethod
    def _decode(data: bytes) -> np.ndarray:
        if not data: raise ImageDecodeError("The uploaded image is empty.")
        try:
            with Image.open(BytesIO(data)) as source:
                image = ImageOps.exif_transpose(source); image.load(); rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc: raise ImageDecodeError("Unable to decode this image.") from exc
        if rgb.ndim != 3 or min(rgb.shape[:2]) < 2: raise ImageDecodeError("This image has invalid dimensions.")
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _resize(self, image: np.ndarray) -> tuple[np.ndarray, bool]:
        h,w = image.shape[:2]
        if max(h,w) <= self.max_image_dimension: return image, False
        scale = self.max_image_dimension/max(h,w)
        return cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA), True
