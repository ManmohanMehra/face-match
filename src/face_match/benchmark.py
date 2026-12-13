"""Biometric verification benchmark on LFW-style folder datasets."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

import numpy as np

from face_match.config import get_settings
from face_match.engine import FaceEngine, NoFaceDetectedError, cosine_similarity
from face_match.image_utils import load_image_bytes

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Standard biometric verification metrics and latency percentiles."""

    pairs_evaluated: int
    positive_pairs: int
    negative_pairs: int
    roc_auc: float
    eer: float
    optimal_threshold: float
    accuracy_at_eer: float
    tar_at_far_1e_2: float
    tar_at_far_1e_3: float
    latency_p50_ms: float
    latency_p95_ms: float


def compute_roc_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """Compute ROC-AUC, EER, optimal threshold, accuracy@EER, TAR@1e-2, TAR@1e-3."""
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    sorted_labels = labels[order].astype(np.int32)

    total_pos = int(sorted_labels.sum())
    total_neg = int(len(sorted_labels) - total_pos)
    if total_pos == 0 or total_neg == 0:
        raise ValueError("Benchmark requires both positive and negative pairs.")

    tps = np.cumsum(sorted_labels)
    fps = np.cumsum(1 - sorted_labels)
    tpr = np.concatenate(([0.0], tps / total_pos, [1.0]))
    fpr = np.concatenate(([0.0], fps / total_neg, [1.0]))
    thresholds = np.concatenate(([1.0], sorted_scores, [-1.0]))

    roc_auc = float(np.trapezoid(tpr, fpr))

    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    opt_threshold = float(thresholds[eer_idx])

    preds = (scores >= opt_threshold).astype(np.int32)
    accuracy = float((preds == labels).mean())

    def _tar_at_far(target_far: float) -> float:
        valid = np.where(fpr <= target_far)[0]
        return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0

    return (
        roc_auc,
        eer,
        opt_threshold,
        accuracy,
        _tar_at_far(1e-2),
        _tar_at_far(1e-3),
    )


def _sample_lfw_pairs(
    root_dir: Path,
    num_pos: int,
    num_neg: int,
    seed: int = 42,
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Deterministically sample positive (same-person) and negative (different-person) pairs."""
    rng = random.Random(seed)
    by_person: dict[str, list[Path]] = {}
    for person_dir in sorted(root_dir.iterdir()):
        if not person_dir.is_dir() or person_dir.name.startswith("."):
            continue
        imgs = sorted(
            p
            for p in person_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if imgs:
            by_person[person_dir.name] = imgs

    multi_photo_people = [name for name, imgs in by_person.items() if len(imgs) >= 2]
    all_people = list(by_person.keys())
    if not multi_photo_people or len(all_people) < 2:
        raise ValueError(f"Not enough multi-photo identities in {root_dir}.")

    pos_candidates: list[tuple[Path, Path]] = []
    for name in multi_photo_people:
        imgs = by_person[name]
        # Pair consecutive photos so no single celebrity dominates all positive pairs.
        for i in range(min(len(imgs) - 1, 5)):
            pos_candidates.append((imgs[i], imgs[i + 1]))

    rng.shuffle(pos_candidates)
    pos_pairs = pos_candidates[:num_pos]

    neg_pairs: list[tuple[Path, Path]] = []
    seen_neg: set[tuple[Path, Path]] = set()
    while len(neg_pairs) < num_neg:
        p1, p2 = rng.sample(all_people, 2)
        pair = (rng.choice(by_person[p1]), rng.choice(by_person[p2]))
        if pair not in seen_neg:
            seen_neg.add(pair)
            neg_pairs.append(pair)

    return pos_pairs, neg_pairs


def run_benchmark(
    root_dir: Path,
    num_pos: int = 300,
    num_neg: int = 300,
    seed: int = 42,
) -> BenchmarkMetrics:
    """Run LFW 1:1 verification benchmark and return biometric metrics."""
    cfg = get_settings()
    engine = FaceEngine(cfg)
    engine.warmup()

    pos_pairs, neg_pairs = _sample_lfw_pairs(root_dir, num_pos, num_neg, seed=seed)
    unique_paths = sorted({p for pair in (pos_pairs + neg_pairs) for p in pair})

    embeddings: dict[Path, np.ndarray] = {}
    latencies_ms: list[float] = []

    print(
        f"Embedding {len(unique_paths)} unique images from {root_dir} "
        f"({len(pos_pairs)} pos + {len(neg_pairs)} neg pairs)...",
        flush=True,
    )
    for idx, img_path in enumerate(unique_paths, start=1):
        pil_img = load_image_bytes(img_path.read_bytes(), max_bytes=cfg.max_image_bytes)
        t0 = time.perf_counter()
        try:
            face = engine.extract_primary_face(pil_img)
            embeddings[img_path] = face.embedding
        except NoFaceDetectedError:
            pass
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if idx % 200 == 0:
            print(f"  Embedded {idx}/{len(unique_paths)} images...", flush=True)

    scores: list[float] = []
    labels: list[int] = []
    for a, b in pos_pairs:
        if a in embeddings and b in embeddings:
            scores.append(cosine_similarity(embeddings[a], embeddings[b]))
            labels.append(1)
    for a, b in neg_pairs:
        if a in embeddings and b in embeddings:
            scores.append(cosine_similarity(embeddings[a], embeddings[b]))
            labels.append(0)

    scores_arr = np.asarray(scores, dtype=np.float32)
    labels_arr = np.asarray(labels, dtype=np.int32)
    roc_auc, eer, opt_thr, acc, tar_1e2, tar_1e3 = compute_roc_metrics(
        scores_arr, labels_arr
    )

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return BenchmarkMetrics(
        pairs_evaluated=len(scores),
        positive_pairs=int(labels_arr.sum()),
        negative_pairs=int(len(labels_arr) - labels_arr.sum()),
        roc_auc=round(roc_auc, 5),
        eer=round(eer, 5),
        optimal_threshold=round(opt_thr, 4),
        accuracy_at_eer=round(acc, 5),
        tar_at_far_1e_2=round(tar_1e2, 5),
        tar_at_far_1e_3=round(tar_1e3, 5),
        latency_p50_ms=round(float(np.percentile(lat_arr, 50)), 2),
        latency_p95_ms=round(float(np.percentile(lat_arr, 95)), 2),
    )


def format_markdown_table(metrics: BenchmarkMetrics) -> str:
    """Format benchmark results as a GitHub-flavored Markdown table."""
    return "\n".join(
        [
            "| Metric | Value |",
            "| --- | --- |",
            f"| Pairs Evaluated | {metrics.pairs_evaluated} ({metrics.positive_pairs} pos / {metrics.negative_pairs} neg) |",
            f"| **ROC-AUC** | **{metrics.roc_auc:.4f}** |",
            f"| **Accuracy @ EER** | **{metrics.accuracy_at_eer * 100:.2f}%** |",
            f"| **EER (Equal Error Rate)** | **{metrics.eer * 100:.2f}%** |",
            f"| Optimal Cosine Threshold | `{metrics.optimal_threshold:.4f}` |",
            f"| TAR @ FAR = 1% (1e-2) | `{metrics.tar_at_far_1e_2 * 100:.2f}%` |",
            f"| TAR @ FAR = 0.1% (1e-3) | `{metrics.tar_at_far_1e_3 * 100:.2f}%` |",
            f"| Inference Latency (p50 / p95) | `{metrics.latency_p50_ms:.1f} ms` / `{metrics.latency_p95_ms:.1f} ms` |",
        ]
    )


def main() -> None:
    """CLI entrypoint for LFW verification benchmarking."""
    parser = argparse.ArgumentParser(
        description="Evaluate SCRFD + ArcFace ONNX verification metrics on an LFW dataset."
    )
    parser.add_argument("directory", type=Path, help="Path to LFW-style dataset folder.")
    parser.add_argument("--pos-pairs", type=int, default=300, help="Positive pairs to evaluate.")
    parser.add_argument("--neg-pairs", type=int, default=300, help="Negative pairs to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for pair sampling.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    metrics = run_benchmark(
        root_dir=args.directory,
        num_pos=args.pos_pairs,
        num_neg=args.neg_pairs,
        seed=args.seed,
    )
    print("\n" + format_markdown_table(metrics) + "\n")
    if args.json_out:
        args.json_out.write_text(json.dumps(asdict(metrics), indent=2))
        print(f"Saved JSON metrics to {args.json_out}")


if __name__ == "__main__":
    main()
