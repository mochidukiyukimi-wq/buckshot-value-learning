"""Drive native sessions; only completed root label collections become training data."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
import time

import numpy as np
import torch

from .. import _native as native
from ..model.encoding import validate_features
from ..model.support import logits_to_value
from ..observability.metrics import Metrics
from .ema import FrozenTeacher, freeze_teacher as freeze_teacher


class SearchResourceLimit(RuntimeError):
    pass


@dataclass
class TrainingBatch:
    features: np.ndarray
    values: np.ndarray
    keys: list[bytes]
    results: list
    metrics: Metrics


@torch.inference_mode()
def evaluate_frontier(
    teacher: FrozenTeacher,
    features: np.ndarray,
    support: torch.Tensor,
    batch_size: int,
    metrics: Metrics | None = None,
) -> np.ndarray:
    teacher.verify_unchanged()
    validate_features(features)
    outputs = []
    device = next(teacher.model.parameters()).device
    sync_cuda = metrics is not None and device.type == "cuda"
    for start in range(0, len(features), batch_size):
        actual = np.ascontiguousarray(features[start : start + batch_size])
        transfer_start = time.perf_counter()
        tensor = torch.from_numpy(actual).to(device)
        if sync_cuda:
            torch.cuda.synchronize(device)
        transfer_seconds = time.perf_counter() - transfer_start
        inference_start = time.perf_counter()
        logits = teacher.model.predict_logits(tensor)
        values = logits_to_value(logits, support).clamp(0, 1)
        if sync_cuda:
            torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter() - inference_start
        transfer_start = time.perf_counter()
        outputs.append(values.cpu().numpy())
        transfer_seconds += time.perf_counter() - transfer_start
        if metrics:
            metrics.record_inference(len(actual), inference_seconds, transfer_seconds)
    teacher.verify_unchanged()
    return np.concatenate(outputs) if outputs else np.empty(0, np.float32)


def make_training_batch(
    roots,
    teacher: FrozenTeacher,
    support,
    search_config,
    work_budget: int = 128,
    heartbeat=None,
) -> TrainingBatch:
    if not roots:
        raise ValueError("At least one root state is required")
    sessions = [
        native.SearchSession(root, search_config, teacher.version) for root in roots
    ]
    features_by_root = [[] for _ in roots]
    values_by_root = [[] for _ in roots]
    keys_by_root = [[] for _ in roots]
    results = [None for _ in roots]
    metrics = Metrics(root_count=len(roots))
    max_workers = min(len(sessions), max(1, os.cpu_count() or 1), 8)
    executor = ThreadPoolExecutor(max_workers=max_workers) if max_workers > 1 else None
    try:
        while any(result is None for result in results):
            active_indices = [
                index for index, result in enumerate(results) if result is None
            ]
            search_start = time.perf_counter()
            if executor is not None and len(active_indices) > 1:
                progresses = list(
                    executor.map(
                        lambda index: sessions[index].advance(work_budget),
                        active_indices,
                    )
                )
            else:
                progresses = [
                    sessions[index].advance(work_budget) for index in active_indices
                ]
            metrics.search_seconds += time.perf_counter() - search_start

            requests = []
            for root_index, progress in zip(active_indices, progresses, strict=True):
                session = sessions[root_index]
                if progress.status == native.SearchStatus.RESOURCE_LIMIT:
                    metrics.resource_limit += 1
                    metrics.incomplete_roots = sum(result is None for result in results)
                    raise SearchResourceLimit(
                        f"Root {root_index} exceeded search capacity; no partial labels are accepted"
                    )
                if progress.status == native.SearchStatus.NEEDS_VALUES:
                    if progress.request.evaluator_version != teacher.version:
                        raise RuntimeError("Evaluation version mismatch")
                    requests.append(
                        (root_index, progress.request, progress.request.features)
                    )
                if progress.status in (
                    native.SearchStatus.NEEDS_LABEL_DRAIN,
                    native.SearchStatus.COMPLETE,
                ):
                    drained = session.take_labels(search_config.label_buffer_size)
                    while len(drained["values"]):
                        features_by_root[root_index].append(drained["features"])
                        values_by_root[root_index].append(drained["values"])
                        keys_by_root[root_index].extend(drained["keys"])
                        drained = session.take_labels(search_config.label_buffer_size)
                if progress.status == native.SearchStatus.COMPLETE:
                    results[root_index] = session.result()
                    metrics.record_search(results[root_index].stats)
            if requests:
                concatenated = np.concatenate([request[2] for request in requests])
                predictions = evaluate_frontier(
                    teacher,
                    concatenated,
                    support,
                    search_config.value_batch_size,
                    metrics,
                )
                offset = 0
                for root_index, request, features in requests:
                    rows = len(features)
                    sessions[root_index].submit_values(
                        request.request_id,
                        np.ascontiguousarray(predictions[offset : offset + rows]),
                    )
                    offset += rows
            if heartbeat:
                heartbeat()
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    teacher.verify_unchanged()
    all_features = [batch for batches in features_by_root for batch in batches]
    all_values = [batch for batches in values_by_root for batch in batches]
    keys = [key for root_keys in keys_by_root for key in root_keys]
    metrics.teacher_rows = sum(len(values) for values in all_values)
    return TrainingBatch(
        np.concatenate(all_features), np.concatenate(all_values), keys, results, metrics
    )


def generate_root_labels(root, teacher, support, search_config, work_budget=128):
    return make_training_batch([root], teacher, support, search_config, work_budget)
