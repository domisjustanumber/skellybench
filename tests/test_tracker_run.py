"""``tracker-run`` against a fake skellytracker: a small package that writes the contract files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from skellybench import tracker
from skellybench.__main__ import main
from skellybench.schema import validate_benchmark_report

FAKE_TRACKER = '''
import hashlib, json, os, sys
from pathlib import Path

args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
ep, out = args["--ep"], Path(args["--out"])
if ep in ("directml", "openvino"):
    print("a warning", file=sys.stderr)
    print("ProviderError: cannot load " + str(Path.home() / "a folder" / "ep.dll"), file=sys.stderr)
    sys.exit(3 if ep == "directml" else 4)
params = json.loads(Path(args["--pipeline"]).read_text())["nodes"][0]["params"]
ids = sorted(image["id"] for image in json.loads(Path(args["--coco"]).read_text())["images"])
images_hash = hashlib.sha256("\\n".join(map(str, ids)).encode()).hexdigest()
if os.environ.get("FAKE_FAULT") == "images":
    images_hash = "0" * 64
gpu = ep != "cpu"
used = "cpu" if os.environ.get("FAKE_FAULT") == "fallback" else ep
node = {"id": "person", "type": "onnx_model", "key": params["key"], "size": params["size"], "precision": params["precision"],
        "sidecar_sha256": "a" * 64, "artifact_sha256": "b" * 64, "artifact_filename": "yolox-person-m_b3_fp16.onnx",
        "input_width": 640, "input_height": 640,
        "execution": {"requested_ep": ep, "used_ep": used, "device": None, "gpu_uuid": None, "ep_device_id": "0" if gpu else None,
                      "ep_options": {}, "cpu_nodes": 2, "cpu_op_types": ["Resize"], "cpu_threads": None if gpu else 4},
        "stage_providers": {"preprocess": None, "inference": "FakeExecutionProvider", "postprocess": None},
        "a_new_key": 1}
lines = [{"schema": "skellytracker.timing/1", "image_list_sha256": images_hash, "nodes": [node]}]
for index in range(len(ids)):
    scale = 100 if index == 0 else 1
    for name, span, ms in (("person", "preprocess", 1), ("person", "inference", 6), ("person", "postprocess", 2), ("pipeline", "run", 10)):
        lines.append({"images": [{"frame_index": index, "camera_id": 0}], "node_id": name, "span": span,
                      "start_ns": 0, "end_ns": ms * scale * 1_000_000})
(out / "timing.jsonl").write_text("\\n".join(map(json.dumps, lines)))
if "--taps" in args:
    folder = Path(args["--taps"]) / "person-boxes"
    folder.mkdir(parents=True)
    rows = [{"image_id": image_id, "bbox": [10, 10, 50, 50], "score": 0.9, "class": "person"} for image_id in ids]
    (folder / "boxes.jsonl").write_text("\\n".join(map(json.dumps, rows)))
    (folder / "tap.json").write_text(json.dumps({"schema": "skellytracker.tap/1", "record_count": len(rows), "image_list_sha256": images_hash}))
'''


@pytest.fixture
def run(tmp_path, monkeypatch):
    package = tmp_path / "source" / "skellytracker"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text(FAKE_TRACKER)
    monkeypatch.setenv("PYTHONPATH", str(package.parent))
    coco = tmp_path / "instances.json"
    coco.write_text(json.dumps({
        "info": {}, "images": [{"id": index, "file_name": f"{index}.jpg", "width": 100, "height": 100} for index in (3, 1, 2, 4)],
        "annotations": [{"id": index, "image_id": index, "category_id": 7, "bbox": [10, 10, 50, 50], "area": 2500, "iscrowd": 0}
                        for index in (1, 2, 3, 4)],
        "categories": [{"id": 7, "name": "person"}, {"id": 8, "name": "dog"}]}))

    def call(*extra: str) -> tuple[int, dict[tuple[str, str], dict]]:
        exports = tmp_path / "exports"
        code = main(["tracker-run", "--tracker-python", sys.executable, "--detector", "yolox-person@exporter:m:fp16",
                     "--coco", str(coco), "--images", str(tmp_path), "--dataset", "coco-test", "--exports", str(exports),
                     "--passes", "2", *extra])
        reports = {}
        for path in exports.rglob("*.json"):
            if ".predictions." not in path.name:
                report = json.loads(path.read_text(encoding="utf-8"))
                validate_benchmark_report(report)
                assert path.with_suffix(".html").is_file()
                reports[report["execution"]["provider"]["key"], report["benchmark_type"]] = report
        return code, reports

    return call


def test_writes_an_accuracy_and_a_speed_report_for_each_provider(run):
    code, reports = run("--ep", "cpu", "--ep", "cuda")
    assert code == 0
    assert set(reports) == {(ep, kind) for ep in ("cpu", "cuda") for kind in ("accuracy", "performance")}
    accuracy = reports["cpu", "accuracy"]
    assert accuracy["accuracy"]["metrics"]["values"]["ap"] == pytest.approx(1.0)
    assert accuracy["accuracy"]["evaluation"]["category_ids"] == [7]
    assert accuracy["dataset"]["images_used"] == 4 and accuracy["dataset"]["selection"] == "all"
    assert "skellytracker" in accuracy["environment"]["package_sources"]
    timing = reports["cuda", "performance"]["performance"]["records"][0]["timing"]
    assert timing["ms_per_image"] == pytest.approx(10)  # the slow first image is left out
    assert timing["stages_ms_per_image"] == pytest.approx({"preprocess": 1, "inference": 6, "postprocess": 2})
    assert timing["pass_ms_per_image"] == pytest.approx([10, 10]) and timing["cv"] == 0
    assert reports["cuda", "performance"]["execution"]["cpu_nodes"] == 2


def test_a_failed_provider_gets_a_report_and_the_others_continue(run):
    code, reports = run("--ep", "directml", "--ep", "openvino", "--ep", "cpu")
    assert code == 1
    assert reports["cpu", "performance"]["status"] == "measured"
    failed = reports["directml", "accuracy"]
    assert failed["status"] == "unavailable" and reports["openvino", "accuracy"]["status"] == "error"
    assert failed["subject"] == reports["cpu", "accuracy"]["subject"]
    assert failed["reason"].startswith("skellytracker exit code 3: ProviderError: cannot load")
    assert str(Path.home()) not in failed["reason"] and Path.home().name not in failed["reason"]


@pytest.mark.parametrize("fault", ["images", "fallback"])
def test_a_wrong_image_list_or_provider_gives_no_result(run, monkeypatch, capsys, fault):
    monkeypatch.setenv("FAKE_FAULT", fault)
    code, reports = run("--ep", "cuda")
    assert code == 1 and not reports
    assert "no report" in capsys.readouterr().out


def test_images_limit_is_recorded(run):
    _, reports = run("--ep", "cpu", "--images-limit", "2")
    dataset = reports["cpu", "accuracy"]["dataset"]
    assert (dataset["images_used"], dataset["images_available"], dataset["limit"]) == (2, 4, 2)


def test_the_median_pass_is_the_result():
    passes = [{"ms_per_image": value, "tag": value} for value in (30.0, 10.0, 20.0)]
    combined = tracker.combine_passes(passes)
    assert combined["tag"] == 20.0 and combined["cv"] == pytest.approx(0.5)


@pytest.mark.parametrize(("line", "expected"), [
    (r"Error: C:\Users\user\x.onnx is bad", "Error: x.onnx is bad"),
    ("Error: '/home/user/a/x.onnx' is bad", "Error: 'x.onnx' is bad"),
    ("see https://example.com/a/b on CPU/GPU", "see https://example.com/a/b on CPU/GPU"),
    ("\x1b[0;93mlast line\x1b[m\n\n", "last line"),
    ("", "no message"),
])
def test_failure_reason_has_no_local_folder(line, expected):
    assert tracker.failure_reason(line, 1) == f"skellytracker exit code 1: {expected}"


def test_detector_text():
    assert tracker.parse_detector("a@b:m:fp16") == ("a@b", "m", "fp16")
    with pytest.raises(ValueError):
        tracker.parse_detector("a@b:m")
