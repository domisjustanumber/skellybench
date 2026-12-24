# Report API and data structures (schema version 3)

This document uses ASD-STE100 Simplified Technical English.

The JSON payloads are the source data. HTML pages are rendered from them.
Examples abbreviate values with `…`.

## Typical producer flow

```python
from datetime import UTC, datetime
from skellybench import (
    PerformanceProtocol, accuracy_entry, accuracy_protocol, blocks, build_benchmark_report,
    build_model_report, compare_metrics, encode_columns, make_run_id, read_predictions_file,
    report_id_for, score_columns, write_benchmark_predictions, write_benchmark_report, write_model_report,
)
from skellybench.probes import docker, local
from skellybench.render import claim_run, render_family, write_run_summary

machine = local.collect(repository=".", lock_file="uv.lock")
host = blocks.build_host(machine, docker.collect())
environment = blocks.build_environment(machine, host)
run_id = make_run_id(host["hostname"], datetime.now(UTC))
run = blocks.build_run(run_id=run_id, started_at=…, command=machine["command"],
                       producer=blocks.build_producer(name="my-exporter", version="1.0", git=machine["git"],
                                                      lock_file_sha256=machine["lock_file_sha256"]))
claim_run(exports_root, {"run_id": run_id, "command": run["command"], "hostname": host["hostname"]})

# Accuracy: write predictions first, score the stored data, then write the report.
report_id = report_id_for(subject, "accuracy", execution, run_id)
reference = write_benchmark_predictions(family_dir, subject_id=subject["subject_id"], report_id=report_id,
                                        columns=encode_columns(image_ids=…, per_image=300, category_ids=…,
                                                               bboxes=…, scores=…))
scored = score_columns(read_predictions_file(family_dir / reference["filename"]), annotation_file)
report = build_benchmark_report(benchmark_type="accuracy", status="measured", run=run, host=host,
                                environment=environment, execution=execution, subject=subject, dataset=…,
                                protocol=accuracy_protocol(batch_size=1, images=5000, evaluation=…,
                                                           stage_definitions=…),
                                performance=…, accuracy={"evaluation": …, "metrics": scored.as_metrics_block(),
                                                         "method": blocks.build_accuracy_method(…),
                                                         "predictions": reference, "pair": …})
write_benchmark_report(family_dir, report)

# Performance: one record per mode, with the stage breakdown.
protocol = PerformanceProtocol(excluded_stages=("letterbox",), stage_definitions=…)
report = build_benchmark_report(benchmark_type="performance", status="measured", …,
                                protocol=protocol.block(batch_size=1), performance={"records": […]})
write_benchmark_report(family_dir, report)

# Model: the dataset block comes from the dataset of accuracy.self.
model = build_model_report(report_id=…, created_run_id=run_id, model=…, creation=…,
                           accuracy_self=accuracy_entry(family_dir, self_json), …)
write_model_report(family_dir, model)

render_family(family_dir)
write_run_summary(exports_root, {"run_id": run_id, "status": "finished", …})
```

## Shared blocks

### `run`

```json
{
  "run_id": "20261020T153239Z-gerald",
  "started_at": "2026-10-20T15:32:39+00:00",
  "command": "uv run python export_all.py --sizes nano",
  "producer": {"name": "roboflow-exporter", "version": "0.1.0", "git_commit": "b34e351…",
               "git_dirty": false, "git_diff_sha256": null, "lock_file_sha256": "…"}
}
```

`run_id` is `<UTC YYYYMMDDTHHMMSSZ>-<hostname slug>`. The slug is lowercase `[a-z0-9-]`.

### `host`

```json
{
  "hostname": "Gerald",
  "os": {"name": "Windows", "version": "10.0.26300", "release": "11", "distribution": "Windows-11-…", "arch": "AMD64"},
  "virtualization": {"is_wsl": false, "is_container": false, "container_runtime": null, "is_vm": false, "hypervisor": null},
  "cpu": {"name": "Intel(R) Core(TM) i7-14700K", "short_name": "i7-14700K", "physical_cores": 20, "logical_cores": 28},
  "memory": {"total_mb": 65244},
  "gpus": [{"uuid": "GPU-…", "vendor": "nvidia", "pci_bus_id": "00000000:01:00.0", "name": "NVIDIA GeForce RTX 3070",
            "short_name": "RTX 3070", "driver": "610.88", "vram_mb": 8192}],
  "container": null,
  "cuda_device_order": null,
  "hardware_fingerprint": "sha256:…"
}
```

In a container, `container` holds `runtime`, `container_id`, `image`, `image_digest`, `base_os`,
`limits` (`cpu_quota_cores`, `cpuset`, `memory_limit_mb`), `gpu_runtime`, and `host_hostname`.

### `environment`

```json
{
  "python": {"implementation": "CPython", "version": "3.14.2", "build": "…", "compiler": "…"},
  "packages": {"numpy": "2.5.4", "onnxruntime-gpu": "1.31.0", "…": "…"},
  "package_sources": {"skellybench": {"vcs": "git", "url": "https://github.com/…", "commit": "7eb6bde…"}},
  "environment_fingerprint": "sha256:…"
}
```

`packages` holds every installed distribution. `package_sources` holds only packages that were not
installed from an index.

#### External environment

Another process can collect an environment, for example a Docker container.
`probes` did not run there. Build the block with `blocks.build_external_environment`:

```python
environment = blocks.build_external_environment(
    python={"implementation": "CPython", "version": "3.8.20"},
    packages={"torch": "2.0.0", "mmdet": "3.1.0"},
    package_sources=None,
    container={"image": "domscott/openmmlab-exporter", "tag": "df-0123456789ab",
               "digest": "sha256:…", "dockerfile_sha256": "…", "published": True},
    collected_by="exporter:docker",
)
```

The block has the normal fields plus two more:

| Field | Meaning |
|---|---|
| `collected_by` | Who collected the data, for example `"exporter:docker"`. A string. |
| `container` | `{image, tag, digest, dockerfile_sha256, published}`, or `null`. |

`digest` is `sha256:` plus 64 lowercase hex characters, or `null`.
`dockerfile_sha256` is 64 lowercase hex characters, or `null`.
`published` is a boolean.
`environment_fingerprint` covers every field of the block.
The validator accepts both fields on any `environment` block.
The benchmark page shows `collected_by` and the container image.

### `execution`

```json
{
  "runtime": "onnxruntime", "runtime_version": "1.31.0",
  "provider": {"key": "cuda", "slug": "cuda", "label": "CUDA", "ep_name": "CUDAExecutionProvider", "options": {…}},
  "device": {"kind": "gpu", "name": "NVIDIA GeForce RTX 3070", "short_name": "RTX 3070",
             "host_gpu_uuid": "GPU-…", "ep_device_id": 0},
  "drivers": {"nvidia_driver": "610.88", "loaded_libraries": {"cudnn64_9.dll": "9.24.0"}},
  "label": "CUDA (RTX 3070)"
}
```

`label` is `"<provider label> (<device short name>)"`. Charts use it as the category.

Three more fields are optional:

| Field | Meaning |
|---|---|
| `cpu_nodes` | The number of model operators that ran on the CPU, or `null`. The page shows a warning when it is not 0 for a GPU device. |
| `cpu_op_types` | The types of these operators. |
| `cpu_threads` | The threads of the session on the CPU provider, or `null`. |

## Benchmark report

```json
{
  "schema_version": 3, "kind": "benchmark_report",
  "benchmark_type": "accuracy", "status": "measured",
  "report_id": "rfdetr-nano_b1_fp32.accuracy.cuda.20261020T153239Z-gerald",
  "generated_at": "…",
  "run": {…}, "host": {…}, "environment": {…}, "execution": {…},
  "subject": {"subject_id": "rfdetr-nano_b1_fp32", "model_report_id": "rfdetr-nano_b1_fp32", "model_id": "rfdetr-nano",
              "format": "onnx", "precision": "fp32", "batch_size": 1, "batch_agnostic": false,
              "artifact": {"filename": "rfdetr-nano_b1_fp32.onnx", "sha256": "…", "size_bytes": 107824324},
              "input": {"width": 384, "height": 384}},
  "dataset": {"name": "coco-val2017", "split": "val2017", "annotation_file": "instances_val2017.json",
              "categories": [{"id": 1, "name": "person"}], "annotation_sha256": "…", "image_list_sha256": "…",
              "images_available": 5000, "images_used": 5000, "selection": "all", "limit": null},
  "protocol": {"benchmark_type": "accuracy", "timing_scope": "end_to_end", "protocol_id": "…", …},
  "performance": {"records": [{"mode": "host", "timing_scope": "end_to_end",
                               "timing": {"images_per_second": …, "ms_per_image": …,
                                          "stages_ms_per_image": {"preprocess": …, "inference": …, "postprocess": …}}}]},
  "accuracy": {
    "evaluation": {"iou_type": "bbox", "max_dets": 100, "category_ids": [1], …},
    "method": {"decode": {…}, "scorer": {"tool": "faster-coco-eval", "version": "1.8.0"}, "scored_by": "skellybench"},
    "metrics": {"tool": "faster-coco-eval", "version": "1.8.0", "values": {"ap": …, "ap50": …, …}},
    "predictions": {"filename": "benchmarks/…/….predictions.json", "file_sha256": "…", "data_sha256": "…",
                    "format": "coco_detections_columnar_v1", "record_count": 1500000},
    "pair": {"run_id": "…", "partner_report_id": "…"}
  }
}
```

### `accuracy.evaluation` and `accuracy.method`

`accuracy.evaluation` holds only the settings that both passes of a pair share:
the annotation, `category_ids`, the IoU type, `max_dets`, and the image selection.
A model report compares `evaluation` of the two passes. They must be equal.

`accuracy.method` is required. It holds the parts that belong to one pass. Nobody compares it.

| Field | Meaning |
|---|---|
| `decode` | A free-form mapping. It says how the pass turned model output into detections. |
| `scorer` | `{tool, version}`. `tool` must equal `accuracy.metrics.tool`. `version` can be `null`. |
| `scored_by` | `"skellybench"` or `"source_tool"`. |

`blocks.build_accuracy_method(decode=…, scorer_tool=…, scorer_version=…, scored_by=…)` builds the block.
`ScoringResult.as_scorer_block()` gives the `scorer` part.
The `protocol_id` of an accuracy report covers `evaluation` and does not cover `method`.

A performance report has `benchmark_type: "performance"`, no `accuracy` block, and one record per
mode (`device` or `host`). A report whose `status` is `unavailable` or `error` has a `reason`.

### `dataset`

| Field | Accuracy report | Performance report |
|---|---|---|
| `name` | Required. For example `"coco-val2017"`. | Required. |
| `split` | Optional. For example `"val2017"`. A model report needs it. | Optional. |
| `annotation_file` | Required. The file name, for example `"instances_val2017.json"`. | `null` or absent. |
| `categories` | Required. A non-empty list of `{id, name}` with unique ids. | `null` or absent. |
| `annotation_sha256` | Required. | `null` or absent. |
| `image_list_sha256` | Required. | Required. |
| `images_used`, `images_available` | Required (`images_available` can be `null`). | The same. |
| `selection`, `limit` | `selection` is required. `limit` can be `null`. | The same. |

A performance pass reads no annotations. It states only the image source: the image set, the selection
(for example `"stride sample of 120"`) and the image list hash. Do not invent annotation values.
When a performance report has `annotation_file` or `categories`, the validator checks them.

### Performance timing

Each record of `performance.records` has a `timing` block. This also applies to the record of an
accuracy report.

```json
{
  "mode": "device",
  "timing_scope": "end_to_end",
  "timing": {
    "images_per_second": 255.1,
    "ms_per_image": 3.92,
    "stages_ms_per_image": {"preprocess": 1.81, "inference": 1.51, "postprocess": 0.28},
    "stage_providers": {"preprocess": null, "inference": "CUDAExecutionProvider", "postprocess": "CUDAExecutionProvider"},
    "excluded_ms_per_image": {"letterbox": 0.85},
    "batch_ms_p50": 11.8, "batch_ms_p95": 12.4, "cv": 0.01
  }
}
```

| Field | Rule |
|---|---|
| `images_per_second` | Required. A finite number. |
| `ms_per_image` | Optional. A number >= 0. It is the end-to-end time. |
| `stages_ms_per_image` | Required. Exactly `preprocess`, `inference` and `postprocess`. Each value is a number >= 0, or `null` when the pass did not measure the stage. |
| `stage_providers` | Optional. Exactly the same three keys. Each value is a string (the execution provider name) or `null`. |
| `excluded_ms_per_image` | Optional. A stage name to a number >= 0. Each key must be in `protocol.excluded_stages`. |

The stages do not need to add up to `ms_per_image`. The pages show the rest as "other":
`ms_per_image` minus the sum of the stages. "Other" is blank when a stage is `null`.
A pass that has no breakdown, for example a source pass that `tools/test.py` times as one wall time,
writes `null` for each stage. Do not make up a split.

```json
{"images_per_second": 41.7, "stages_ms_per_image": {"preprocess": null, "inference": null, "postprocess": null}}
```

When a record has a measured stage, `protocol.stage_definitions` must define the mode of the record.
The validator rejects the old key `stage_ms_per_image`.

## Predictions file

```json
{
  "schema_version": 3, "kind": "benchmark_predictions", "report_id": "…",
  "format": "coco_detections_columnar_v1",
  "image_ids": [139, 285, …], "per_image": 300, "counts": null, "record_count": 1500000,
  "columns": [{"name": "category_id", "dtype": "uint16"}, {"name": "bbox_xywh", "dtype": "float32", "width": 4},
              {"name": "score", "dtype": "float32"}],
  "byte_order": "little", "layout": "column-major", "encoding": "gzip+base64",
  "data_sha256": "…", "data": "H4sI…"
}
```

Set `per_image` when every image has the same count. Else set `counts`, one count per image.

## Model report

```json
{
  "schema_version": 3, "kind": "model_report",
  "report_id": "rfdetr-nano_b1_fp16", "created_run_id": "20261020T153239Z-gerald", "generated_at": "…",
  "model": {"model_id": "rfdetr-nano", "display_name": "RF-DETR Nano", "task": "object-detection",
            "format": "onnx", "precision": "fp16", "batch_size": 1,
            "variant": {"family": "rfdetr", "size": "nano", "size_rank": 0, "precision": "fp16", "batch_size": 1},
            "input": {"width": 384, "height": 384}, "outputs": […],
            "artifact": {"filename": "rfdetr-nano_b1_fp16.onnx", "sha256": "…", "size_bytes": …}, "decode": {…}},
  "dataset": {"name": "coco-val2017", "split": "val2017", "annotation_file": "instances_val2017.json",
              "categories": [{"id": 1, "name": "person"}], "images_used": 5000, "images_available": 5000,
              "selection": "all", "limit": null, "annotation_sha256": "…", "image_list_sha256": "…"},
  "creation": {
    "run": {…}, "host": {…}, "environment": {…},
    "source": {"kind": "checkpoint", "filename": "rf-detr-nano.pth", "url": "https://…", "md5": "…", "sha256": "…"},
    "parent": {"report_id": "rfdetr-nano_b1_fp32", "format": "onnx", "filename": "rfdetr-nano_b1_fp32.onnx", "sha256": "…"},
    "config_sidecar": null,
    "steps": [{"step": "fp16_convert", "tool": "onnxconverter-common", "version": "1.16.0",
               "params": {…}, "repairs": {…}, "input_sha256": "…", "output_sha256": "…"}]
  },
  "accuracy": {
    "self": {"link": {"path": "benchmarks/…json", "sha256": "…"}, "snapshot": {…full benchmark report…}},
    "parent": {"link": {…}, "snapshot": {…}},
    "comparison": {"status": "ok", "deltas": {"delta_ap": …, …}, "thresholds": {"warn_ap": 0.001, "fail_ap": 0.01}},
    "parent_run_id": null
  },
  "accuracy_notes": "Optional text.",
  "performance_notes": "Optional text."
}
```

`self` and `parent` must share the dataset hashes, the batch size, `accuracy.evaluation`, and the
physical device. They do not need the same run.

`accuracy.parent_run_id` records a reused parent pass. Call
`build_model_report(…, parent_run_id="<run id>")` for it.
If the run id of the parent snapshot differs from `created_run_id`, `parent_run_id` must equal the run id
of the parent snapshot. Otherwise it must be `null` or absent.
The model page shows "Parent pass reused from run X".
The model page also shows the `method` of `self` and of `parent` side by side.

`accuracy_notes` and `performance_notes` are optional top-level fields.
Each one is a non-empty string when present.
Pass them to `build_model_report(…, accuracy_notes=…, performance_notes=…)`.
The model page shows them in a "Notes" section.
The family overview puts a small marker next to the model. The note text is the hover text.

`model.variant` lets the family overview group models of any family.

## Excluded stages

`PerformanceProtocol(excluded_stages=("letterbox",))` names the stages that the timing leaves out.
The default is an empty tuple.
`protocol.block(batch_size=…)` writes the list to `protocol.excluded_stages`.
The list is part of the protocol parameters, so it changes `protocol_id`.
The validator checks that every entry is a non-empty string.
The model page shows "excludes: letterbox" under the performance chart and in the performance table.
The benchmark page shows the excluded stages in the protocol section.
Record the time of an excluded stage in `timing.excluded_ms_per_image`. The pages show it as a note.

## Stage definitions

`protocol.stage_definitions` says which work each stage holds. The shape is
`stage_definitions[mode][stage]`, because the mode changes where the device copies happen.
The modes are the record modes: `device` and `host`.

```python
STAGE_DEFINITIONS = {
    "device": {
        "preprocess": "Normalization and NCHW stacking of the letterboxed batch, the IO binding set-up, "
                      "and the host-to-device copy of the input.",
        "inference": "The session run only.",
        "postprocess": "The device-to-host copy of the outputs, then the sidecar decode "
                       "(NMS, unprojection, clamping).",
        "letterbox": "Excluded. Timed separately.",
    },
    "host": {
        "preprocess": "Normalization and NCHW stacking of the letterboxed batch.",
        "inference": "session.run only. It also holds the internal input and output copies of ONNX Runtime.",
        "postprocess": "The sidecar decode (NMS, unprojection, clamping).",
        "letterbox": "Excluded. Timed separately.",
    },
}
protocol = PerformanceProtocol(excluded_stages=("letterbox",), stage_definitions=STAGE_DEFINITIONS)
```

Rules:

- Each mode defines `preprocess`, `inference` and `postprocess` with a non-empty text.
- A mode can also define a stage of `excluded_stages`, for example `letterbox`. Other stage names fail.
- A mode key must be `device` or `host`.
- `PerformanceProtocol` always writes `stage_definitions`. It is `{}` when you give no definitions.
- The definitions are part of `protocol_id`. A change of one text changes the id.
- `accuracy_protocol(…, stage_definitions=…)` takes the same shape. Without it, the accuracy block has no
  `stage_definitions` and its `protocol_id` does not change.

The benchmark page shows the definitions in a table.

## Model report dataset

A model report has a top-level `dataset` block. It comes from its own accuracy pass (`accuracy.self`):

```json
{
  "name": "coco-val2017", "split": "val2017", "annotation_file": "instances_val2017.json",
  "categories": [{"id": 1, "name": "person"}],
  "images_used": 5000, "images_available": 5000, "selection": "all", "limit": null,
  "annotation_sha256": "…", "image_list_sha256": "…"
}
```

- `split`, `annotation_file` and `categories` are required.
- Only the keys above are allowed.
- Each key that the block shares with the dataset of `accuracy.self` must be equal.
- `build_model_report(…, dataset=None)` builds the block from the dataset of `accuracy.self` with
  `blocks.build_model_dataset(snapshot_dataset, **overrides)`. Put `split` in the dataset of the accuracy
  pass, or pass `dataset=blocks.build_model_dataset(…, split="val2017")`.

The model page shows the dataset in the header and in the accuracy section.
The family overview shows each dataset of its models in the header.

## Benchmark a detector in skellytracker

`python -m skellybench tracker-run` benchmarks a person detector. For each detector and each execution
provider it writes one accuracy report and one performance report. skellybench does not import
skellytracker. It runs `python -m skellytracker run` as a subprocess, and reads the timing file
(`skellytracker.timing/1`) and the boxes tap (`skellytracker.tap/1`). It ignores a key that it does not
know. It refuses another `schema` value.

| Option | Meaning |
|---|---|
| `--tracker-python` | The interpreter of an environment that has skellytracker |
| `--detector` | `<key>:<size>:<precision>`. Repeatable. |
| `--ep` | A provider key of skellytracker, for example `trt-rtx`. Repeatable. |
| `--coco`, `--images` | The annotation file and the image folder |
| `--dataset` | The dataset name for the reports |
| `--exports` | The reports go to `<exports>/<model name of the key>/benchmarks/` |
| `--images-limit` | A stride sample of the images, for a quick check |
| `--speed-images` | The number of images in one speed pass. Default: 500 |
| `--passes` | The number of speed passes. Default: 5 |

The two reports use two pipeline files, because one file cannot give a correct value for both:

| | Accuracy | Performance |
|---|---|---|
| Score threshold | 0.01 | The value that the model ships with |
| Boxes for each image | 100 at most | 1 |
| Processes | 1 | One for each pass |

The template `det@1` names this pair of files. A change of a parameter needs a new version of the template.
It supports a detector with an NMS decode only.

Rules for the timing:

- The time of a span is `end_ns` - `start_ns`. `ms_per_image` is the mean of the span `pipeline.run`. It is
  not the sum of the stages.
- The first image of each process is left out.
- skellytracker reads and decodes the image file before the timed call. The protocol gives this as the
  excluded stage `image_read`.
- A performance report holds the timing of the median pass. `pass_ms_per_image` holds the mean of each pass.
  `cv` is the standard deviation of these means, divided by their mean.

Rules for a failure:

- A result is not measured when skellytracker fails, when it used another provider or another image list, or
  when a span or a tap row is missing. The report then has the status `error` and the reason. The status is
  `unavailable` when skellytracker gives the exit code 3. The other providers continue.
- A failed run does not name its model file. Its report takes the `subject` from another provider that ran the
  same detector in the same command. When no provider ran it, the command writes no report for it.
- The exit code of the command is 0 only when each result is measured.

`environment` describes the environment of skellytracker. Its `package_sources.skellytracker` holds the
commit, and `dirty` tells whether the checkout had changes. `run.producer` describes skellybench.

## CUDA device probe

`probes.local.cuda_devices()` calls the CUDA driver API through `ctypes`.
It loads `nvcuda.dll` on Windows and `libcuda.so.1` on Linux.
It calls `cuInit`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetUuid_v2`, `cuDeviceGetName`, and `cuDeviceGetPCIBusId`.

```python
[{"cuda_index": 0, "uuid": "GPU-23465ec5-1fad-462f-0ca0-f27b67213a4b",
  "name": "NVIDIA GeForce RTX 3070", "pci_bus_id": "0000:01:00.0"}]
```

The list follows the CUDA enumeration order. The UUID is the same text as `nvidia-smi` gives.
The probe returns `None` when the library is missing or `cuInit` fails. It never raises.
Pass `loader=<function>` to replace the library loader in a test.
`local.collect()` returns the list as `cuda_devices`.
Use the UUID in `blocks.build_execution(..., gpu_uuid=…)` for a source pass that needs no torch.

## Category filter

`score_columns(columns, annotation, category_ids=None)` and
`score_predictions(predictions, annotation, category_ids=None)` score every ground-truth category by default.
Pass `category_ids=[1]` for person-only AP. The scorer sets `catIds` to the sorted ids.
It raises `ScoringError` when the list is empty or holds an id that is not in the annotation file.
`ScoringResult.category_ids` holds the ids that the scorer used.
Store them in `accuracy.evaluation.category_ids`, so that a pair compares them.

## Pages

| Page | Performance | Dataset |
|---|---|---|
| Benchmark page | Images/s, ms/image, the three stages, "other", stage providers that differ from the pass, the excluded time, and the stage definitions | Name, split, annotation file, categories, images, hashes |
| Model page | The same columns in the performance table and in the chart hover text | A line in the header and in the accuracy section |
| Family overview | Images/s, ms/image, the stages and "other" in "All rows". The hover text has the breakdown. The batch latency is "p50 ms per batch". | A line in the header for each dataset |
| Run summary | Images/s and ms/image for each artifact and mode | — |

A stage that is not measured shows "—", never 0.
The pages show `decode`, `accuracy.evaluation`, the protocol and the step parameters as key/value lists.
Nested blocks, for example `nms`, are indented.

## API

| Function | Module | Purpose |
|---|---|---|
| `local.collect()`, `docker.collect()` | `probes` | Probe the machine and the container |
| `local.cuda_devices()` | `probes` | List CUDA devices with the driver API |
| `build_run`, `build_producer`, `build_host`, `build_environment`, `build_execution` | `blocks` | Build the shared blocks |
| `build_external_environment` | `blocks` | Build an `environment` block that another process collected |
| `make_run_id`, `benchmark_report_id`, `ep_slug` | `paths` | Names |
| `PerformanceProtocol`, `accuracy_protocol` | `protocol` | Protocol blocks with stable IDs. Both take `stage_definitions`. |
| `build_model_dataset` | `blocks` | Build the model report `dataset` block from the dataset of an accuracy pass |
| `validate_timing`, `validate_stage_definitions`, `validate_dataset`, `validate_model_dataset` | `schema` | Validate one timing block, the stage definitions, or a dataset block |
| `encode_columns`, `columns_from_records`, `read_predictions_file` | `predictions` | Predictions files |
| `score_columns`, `score_predictions`, `compare_metrics` | `scoring` | COCO metrics and comparisons. Both scorers take `category_ids`. |
| `build_benchmark_report`, `write_benchmark_predictions`, `write_benchmark_report` | `reports` | Benchmark reports |
| `accuracy_entry`, `build_model_report`, `write_model_report`, `supersede_model_report` | `reports` | Model reports |
| `scan_family`, `read_model_report` | `reports` | Read the reports on disk |
| `claim_run`, `write_run_summary`, `render_family`, `rebuild_all` | `render` | HTML pages |
