"""Benchmark a detector in skellytracker: run it as a subprocess and write reports from its files.

skellybench does not import skellytracker. The contract is its ``run`` command, the timing file
(``skellytracker.timing/1``) and the tap folder (``skellytracker.tap/1``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import statistics
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import blocks
from ._internal.hashing import sha256_file
from .paths import ep_slug, make_run_id
from .predictions import columns_from_records, read_predictions_file
from .probes import docker, local
from .protocol import accuracy_protocol, protocol_block
from .render.site import render_family
from .reports import build_benchmark_report, report_id_for, write_benchmark_predictions, write_benchmark_report
from .schema import ACCURACY, PERFORMANCE, TIMED_STAGES
from .scoring import score_columns

TIMING_SCHEMA = "skellytracker.timing/1"
TAP_SCHEMA = "skellytracker.tap/1"
TEMPLATE = "det@1"
ACCURACY_MIN_SCORE = 0.01
ACCURACY_MAX_INSTANCES = 100
EXIT_PROVIDER_UNAVAILABLE = 3
PROVIDERS = {
    "cpu": ("CPU", "CPUExecutionProvider"),
    "cuda": ("CUDA", "CUDAExecutionProvider"),
    "trt-rtx": ("TensorRT RTX", "NvTensorRTRTXExecutionProvider"),
    "directml": ("DirectML", "DmlExecutionProvider"),
}
STAGE_DEFINITIONS = {
    "host": {
        "preprocess": "The preprocess span of the model node in skellytracker: from the source image to the input array.",
        "inference": "The inference span of the model node: the session run, with its internal copies.",
        "postprocess": "The postprocess span of the model node: from the output arrays to boxes in source pixels.",
        "image_read": "Excluded. skellytracker reads and decodes the image file before the timed call.",
    }
}
# The accuracy protocol has no excluded stages, so it cannot define one.
_ACCURACY_STAGES = {"host": {stage: STAGE_DEFINITIONS["host"][stage] for stage in TIMED_STAGES}}
_ENVIRONMENT_QUERY = """
import importlib.util, json, runpy, sys
probe = runpy.run_path(sys.argv[1])
spec = importlib.util.find_spec("skellytracker")
print(json.dumps({"python": probe["python_info"](), "packages": probe["installed_packages"](),
                  "package_sources": probe["package_sources"](), "origin": spec and spec.origin}))
"""


class TrackerError(RuntimeError):
    """A skellytracker run gave no usable result. ``status`` is the status of its report."""

    def __init__(self, reason: str, status: str = "error") -> None:
        super().__init__(reason)
        self.status = status


def detector_pipeline(key: str, size: str, precision: str, *, accuracy: bool) -> dict[str, Any]:
    """Return the pipeline file of template ``det@1``.

    The accuracy file keeps low scores and 100 boxes and records them. The speed file keeps the
    threshold that the model ships with, for one person, and records nothing.
    """
    params: dict[str, Any] = {"key": key, "size": size, "precision": precision, "max_instances": 1}
    spans = ["pipeline.run", *(f"person.{stage}" for stage in TIMED_STAGES)]
    instrumentation: dict[str, Any] = {"timing_spans": spans}
    if accuracy:
        # shortcut: only a detector with an NMS decode, add the top_k decode with RF-DETR.
        params["max_instances"] = ACCURACY_MAX_INSTANCES
        params["object_decode"] = {"min_score": ACCURACY_MIN_SCORE, "nms": {"post_nms_top_k": ACCURACY_MAX_INSTANCES}}
        instrumentation["taps"] = [{"action": "record", "port": "person.boxes", "name": "person-boxes"}]
    return {
        "schema_version": "2.0.0-alpha.2",
        "pipeline_id": "det",
        "source": {"name": "skellybench", "version": "1"},
        "nodes": [{"id": "person", "type": "onnx_model", "inputs": {"image": "frame.image"}, "params": params}],
        "outputs": {"boxes": "person.boxes"},
        "instrumentation": instrumentation,
    }


def stride_sample(items: Sequence[Any], count: int | None) -> list[Any]:
    """Return *count* items at equal distances, or all items."""
    if count is None or count >= len(items):
        return list(items)
    return [items[index * len(items) // count] for index in range(count)]


def image_list_sha256(image_ids: Iterable[int]) -> str:
    """Return the image list hash of the skellytracker timing contract."""
    return hashlib.sha256("\n".join(str(image_id) for image_id in sorted(image_ids)).encode()).hexdigest()


def _json_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_timing(path: Path, *, image_ids: Sequence[int], ep: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(model node, timing block)`` of a run with one model node. The first image is left out."""
    records = _json_lines(path)
    if not records or records[0].get("schema") != TIMING_SCHEMA:
        raise TrackerError(f"the timing file does not start with a {TIMING_SCHEMA} header")
    header, events = records[0], records[1:]
    if any("schema" in event for event in events):
        raise TrackerError("a session or a parameter changed during the run")
    if header["image_list_sha256"] != image_list_sha256(image_ids):
        raise TrackerError("the run used another image list than the one that skellybench gave")
    models = [node for node in header["nodes"] if node["type"] == "onnx_model"]
    if len(models) != 1:
        raise TrackerError(f"expected one model node, got {len(models)}")
    used = (models[0]["execution"] or {}).get("used_ep")
    if used != ep:
        raise TrackerError(f"the run used the provider {used!r}, not {ep!r}")

    spans: dict[str, dict[int, float]] = {span: {} for span in ("run", *TIMED_STAGES)}
    for event in events:
        if event["span"] in spans:
            spans[event["span"]][event["images"][0]["frame_index"]] = (event["end_ns"] - event["start_ns"]) / 1e6
    expected = set(range(len(image_ids)))
    for span, values in spans.items():
        if set(values) != expected:
            raise TrackerError(f"the span {span!r} has {len(values)} of {len(image_ids)} images")
    if len(image_ids) < 2:
        raise TrackerError("a run needs two or more images, because the first one is left out")
    kept = {span: [values[index] for index in range(1, len(image_ids))] for span, values in spans.items()}
    ordered = sorted(kept["run"])
    mean = statistics.fmean(ordered)
    return models[0], {
        "images_per_second": 1000 / mean,
        "ms_per_image": mean,
        "stages_ms_per_image": {stage: statistics.fmean(kept[stage]) for stage in TIMED_STAGES},
        "stage_providers": models[0]["stage_providers"],
        "batch_ms_p50": statistics.median(ordered),
        "batch_ms_p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def combine_passes(timings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the timing of the median pass, with the time of each pass and their spread (``cv``)."""
    means = [timing["ms_per_image"] for timing in timings]
    median = sorted(timings, key=lambda timing: timing["ms_per_image"])[len(timings) // 2]
    spread = statistics.stdev(means) / statistics.fmean(means) if len(means) > 1 else None
    return {**median, "pass_ms_per_image": means, "cv": spread}


def read_boxes(folder: Path, *, image_ids: Sequence[int], category_id: int) -> list[dict[str, Any]]:
    """Return the COCO records of a boxes tap of the class ``person``."""
    manifest = json.loads((folder / "tap.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != TAP_SCHEMA:
        raise TrackerError(f"the tap is not {TAP_SCHEMA}")
    rows = _json_lines(folder / "boxes.jsonl")
    if len(rows) != manifest["record_count"]:
        raise TrackerError(f"the tap has {len(rows)} rows, but its manifest says {manifest['record_count']}")
    if manifest["image_list_sha256"] != image_list_sha256(image_ids):
        raise TrackerError("the tap has another image list than the run")
    classes = {row["class"] for row in rows} - {"person"}
    if classes:
        raise TrackerError(f"the detector gave other classes than person: {sorted(map(str, classes))}")
    rows.sort(key=lambda row: row["image_id"])
    return [{"image_id": row["image_id"], "category_id": category_id, "bbox": row["bbox"], "score": row["score"]}
            for row in rows]


def failure_reason(stderr: str, returncode: int) -> str:
    """Return the last line of *stderr*, with no local folder and no terminal colours."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", stderr).replace(str(Path.home()), "~").replace(Path.home().as_posix(), "~")
    text = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "no message")
    text = re.sub(r"(?:(?<![A-Za-z])[A-Za-z]:|~|(?<![\w.:/\\]))[\\/]+(?:[^\\/\s'\"]+[\\/]+)*", "", text)
    return f"skellytracker exit code {returncode}: {text}"


def _checkout(origin: Path) -> dict[str, Any]:
    """Return the git revision of the source, or nothing for a package that is installed in an environment."""
    return {} if "site-packages" in origin.parts else local.git_revision(origin.parent) or {}


class DetectorBenchmark:
    """One ``tracker-run`` command: the machine, the images and the folders that each report shares."""

    def __init__(self, *, tracker_python: str, coco: Path, images: Path, exports: Path, dataset: str,
                 images_limit: int | None, speed_images: int, passes: int) -> None:
        self.tracker_python, self.coco, self.images, self.exports = tracker_python, coco, images.resolve(), exports
        self.passes = passes
        annotations = json.loads(coco.read_text(encoding="utf-8"))
        self.available = sorted(annotations["images"], key=lambda image: image["id"])
        self.accuracy_images = stride_sample(self.available, images_limit)
        self.speed_images = stride_sample(self.accuracy_images, speed_images)
        if len(self.speed_images) < 2 or passes < 1:
            raise ValueError("a benchmark needs two or more images and one or more passes")
        person = [item for item in annotations["categories"] if item["name"] == "person"]
        if len(person) != 1:
            raise ValueError(f"{coco.name} must have one category with the name person")
        self.category = {"id": person[0]["id"], "name": "person"}
        self.dataset, self.annotation_sha256 = dataset, sha256_file(coco)

        machine = local.collect()
        self.host = blocks.build_host(machine, docker.collect())
        self.environment = self._tracker_environment()
        started = datetime.now(UTC)
        self.run = blocks.build_run(
            run_id=make_run_id(self.host["hostname"], started), started_at=started.isoformat(), command=machine["command"],
            producer=blocks.build_producer(name="skellybench", version=version("skellybench"), git=_checkout(Path(__file__))))

    def _tracker_environment(self) -> dict[str, Any]:
        """Return the environment of the skellytracker interpreter, with the commit of skellytracker."""
        done = subprocess.run([self.tracker_python, "-c", _ENVIRONMENT_QUERY, local.__file__], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        if done.returncode:
            raise ValueError(f"--tracker-python does not work: {failure_reason(done.stderr, done.returncode)}")
        found = json.loads(done.stdout.splitlines()[-1])
        if not found["origin"]:
            raise ValueError("--tracker-python has no skellytracker")
        sources = found["package_sources"]
        sources["skellytracker"] = {**sources.get("skellytracker", {}), **_checkout(Path(found["origin"]))}
        return blocks.build_external_environment(python=found["python"], packages=found["packages"],
                                                 package_sources=sources, collected_by="skellybench:tracker-python")

    def _track(self, detector: tuple[str, str, str], ep: str, work: Path, *, accuracy: bool) -> tuple[dict, dict]:
        images = self.accuracy_images if accuracy else self.speed_images
        pipeline, coco = work / "det.pipeline.yaml", work / "images.json"
        pipeline.write_text(json.dumps(detector_pipeline(*detector, accuracy=accuracy)), encoding="utf-8")
        coco.write_text(json.dumps({"images": images}), encoding="utf-8")
        command = [self.tracker_python, "-m", "skellytracker", "run", "--pipeline", str(pipeline), "--coco", str(coco),
                   "--images", str(self.images), "--out", str(work), "--ep", ep]
        if accuracy:
            command += ["--taps", str(work / "taps")]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              stdin=subprocess.DEVNULL)
        if done.returncode:
            raise TrackerError(failure_reason(done.stderr, done.returncode),
                               "unavailable" if done.returncode == EXIT_PROVIDER_UNAVAILABLE else "error")
        return read_timing(work / "timing.jsonl", image_ids=[image["id"] for image in images], ep=ep)

    def _subject(self, node: Mapping[str, Any]) -> dict[str, Any]:
        stem = Path(node["artifact_filename"]).stem
        return {
            "subject_id": stem, "model_report_id": stem, "model_id": f"{node['key'].split('@')[0]}-{node['size']}",
            "format": "onnx", "precision": node["precision"], "batch_size": 1, "batch_agnostic": False,
            "artifact": {"filename": node["artifact_filename"], "sha256": node["artifact_sha256"], "size_bytes": None},
            "input": {"width": node["input_width"], "height": node["input_height"]},
        }

    def _execution(self, ep: str, node: Mapping[str, Any] | None = None) -> dict[str, Any]:
        ran = (node or {}).get("execution") or {}
        label, ep_name = PROVIDERS.get(ep, (ep, ep))
        packages = self.environment["packages"]
        runtime = next((packages[name] for name in packages if re.fullmatch(r"onnxruntime(-(?!ep|extensions).*)?", name)), None)
        device_id = ran.get("ep_device_id")
        execution = blocks.build_execution(
            host=self.host, runtime="onnxruntime", runtime_version=runtime, provider_key=ep, provider_slug=ep_slug(ep),
            provider_label=label, ep_name=node["stage_providers"]["inference"] if node else ep_name,
            device_kind="cpu" if ep == "cpu" else "gpu", gpu_uuid=ran.get("gpu_uuid"),
            ep_device_id=None if device_id is None else int(device_id), options=ran.get("ep_options"))
        if ran:
            execution.update({key: ran[key] for key in ("cpu_nodes", "cpu_op_types", "cpu_threads")})
        return execution

    def _dataset(self, images: Sequence[Mapping[str, Any]], *, accuracy: bool) -> dict[str, Any]:
        limited = len(images) < len(self.available)
        return {
            "name": self.dataset,
            "annotation_file": self.coco.name if accuracy else None,
            "categories": [self.category] if accuracy else None,
            "annotation_sha256": self.annotation_sha256 if accuracy else None,
            "image_list_sha256": image_list_sha256(image["id"] for image in images),
            "images_available": len(self.available), "images_used": len(images),
            "selection": f"stride sample of {len(images)}" if limited else "all", "limit": len(images) if limited else None,
        }

    def _write(self, family: Path, **report: Any) -> None:
        payload = build_benchmark_report(run=self.run, host=self.host, environment=self.environment, **report)
        print(f"wrote {write_benchmark_report(family, payload).json.name}")

    def accuracy(self, family: Path, detector: tuple[str, str, str], ep: str) -> dict[str, Any]:
        """Run the accuracy file one time, write its report and return the subject."""
        with tempfile.TemporaryDirectory() as folder:
            node, timing = self._track(detector, ep, Path(folder), accuracy=True)
            image_ids = [image["id"] for image in self.accuracy_images]
            records = read_boxes(Path(folder) / "taps" / "person-boxes", image_ids=image_ids, category_id=self.category["id"])
        subject, execution = self._subject(node), self._execution(ep, node)
        report_id = report_id_for(subject, ACCURACY, execution, self.run["run_id"])
        reference = write_benchmark_predictions(family, subject_id=subject["subject_id"], report_id=report_id,
                                                columns=columns_from_records(records, image_ids))
        scored = score_columns(read_predictions_file(family / reference["filename"]), self.coco,
                               category_ids=[self.category["id"]])
        evaluation = {"iou_type": "bbox", "max_dets": 100, "category_ids": list(scored.category_ids)}
        decode = {"template": TEMPLATE, "min_score": ACCURACY_MIN_SCORE, "max_instances": ACCURACY_MAX_INSTANCES,
                  "sidecar_sha256": node["sidecar_sha256"]}
        self._write(
            family, benchmark_type=ACCURACY, status="measured", execution=execution, subject=subject,
            dataset=self._dataset(self.accuracy_images, accuracy=True),
            protocol=accuracy_protocol(batch_size=1, images=len(image_ids), evaluation=evaluation,
                                       stage_definitions=_ACCURACY_STAGES),
            performance={"records": [{"mode": "host", "timing_scope": "end_to_end", "timing": timing}]},
            accuracy={"evaluation": evaluation, "metrics": scored.as_metrics_block(), "predictions": reference,
                      "method": blocks.build_accuracy_method(decode=decode, scorer_tool=scored.tool,
                                                             scorer_version=scored.version, scored_by="skellybench"),
                      "pair": None})
        return subject

    def performance(self, family: Path, detector: tuple[str, str, str], ep: str) -> dict[str, Any]:
        """Run the speed file one time for each pass, write the report and return the subject."""
        nodes, timings = [], []
        for _ in range(self.passes):
            with tempfile.TemporaryDirectory() as folder:
                node, timing = self._track(detector, ep, Path(folder), accuracy=False)
            nodes.append(node)
            timings.append(timing)
        if any(node != nodes[0] for node in nodes):
            raise TrackerError("the model or its provider settings changed between the passes")
        subject, execution = self._subject(nodes[0]), self._execution(ep, nodes[0])
        protocol = protocol_block({
            "benchmark_type": PERFORMANCE, "version": 1, "runner": "skellytracker run", "template": TEMPLATE,
            "max_instances": 1, "batch_size": 1, "images": len(self.speed_images), "passes": self.passes,
            "first_image": "left out of each pass", "result": "the median pass", "cpu_threads": execution["cpu_threads"],
            "timing_scope": "end_to_end", "excluded_stages": ["image_read"], "stage_definitions": STAGE_DEFINITIONS})
        self._write(
            family, benchmark_type=PERFORMANCE, status="measured", execution=execution, subject=subject,
            dataset=self._dataset(self.speed_images, accuracy=False), protocol=protocol,
            performance={"records": [{"mode": "host", "timing_scope": "end_to_end", "timing": combine_passes(timings)}]})
        return subject

    def benchmark(self, detector: tuple[str, str, str], providers: Sequence[str]) -> bool:
        """Benchmark one detector on each provider. Return ``True`` when each result is measured."""
        family = self.exports / detector[0].split("@")[0]
        subject, failures = None, []
        for ep in providers:
            for benchmark_type, measure in ((ACCURACY, self.accuracy), (PERFORMANCE, self.performance)):
                print(f"{':'.join(detector)} {benchmark_type} on {ep}", flush=True)
                try:
                    subject = measure(family, detector, ep)
                except TrackerError as error:
                    print(f"{error.status}: {error}")
                    failures.append((ep, benchmark_type, error))
        # A failed run does not name its model file. Another provider ran the same file.
        if subject is None:
            print("no report: no provider ran this model, so its file is not known")
            return False
        for ep, benchmark_type, error in failures:
            self._write(family, benchmark_type=benchmark_type, status=error.status, reason=str(error),
                        execution=self._execution(ep), subject=subject)
        render_family(family)
        return not failures


def parse_detector(text: str) -> tuple[str, str, str]:
    """Split ``<key>:<size>:<precision>``."""
    parts = text.rsplit(":", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"{text!r} must be <key>:<size>:<precision>")
    return parts[0], parts[1], parts[2]


def tracker_run(*, detectors: Sequence[str], providers: Sequence[str], **settings: Any) -> bool:
    """Benchmark each detector on each provider. Return ``True`` when each result is measured."""
    if importlib.util.find_spec("faster_coco_eval") is None:
        raise ValueError("tracker-run needs the scoring extra: install skellybench[scoring]")
    parsed = [parse_detector(text) for text in detectors]
    benchmark = DetectorBenchmark(**settings)
    return all([benchmark.benchmark(detector, providers) for detector in parsed])


__all__ = ["TrackerError", "tracker_run"]
