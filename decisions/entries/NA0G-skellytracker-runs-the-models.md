# NA0G — skellytracker runs the models of a benchmark

**Status:** accepted, 2026-12-23 (user).

## Decision

1. **Runner.** skellytracker is the only runner of a converted model. skellybench starts its `run` command
   as a subprocess. It does not import skellytracker, and it has no inference code.
2. **Contract.** skellybench reads the timing file (`skellytracker.timing/1`) and the tap folder
   (`skellytracker.tap/1`) of skellyspecs. It reads the timing events itself.
3. **Two files.** Accuracy and speed use different pipeline files. The accuracy file keeps low scores and
   100 boxes. The speed file is for one image with one person, with the threshold that the model ships with.
4. **Original models.** The exporters run the original models with the library of the vendor. These runs are
   the reference for the accuracy and the speed.
5. **Kit.** This repository now reads files of a skellyspecs spec, so it takes the kit unit `file-formats`
   (ADR-E3SY item 7).

## Reason

- FreeMoCap ships skellytracker. A result of another runner can differ from what a user gets.
- The AP needs the boxes with a low score. The threshold that YOLOX ships with (0.7) removes them.
- The timing helper of skellytracker gives one value for each stage. That is not sufficient for a pipeline
  with two models, which comes later.

## Alternatives rejected

- **Inference code in skellybench.** It is a second implementation of the resize, the decode and the providers.
- **An import of skellytracker.** It adds its dependencies to skellybench, and one environment must then fit both.
- **One pipeline file.** It gives a low AP, or a speed for 100 boxes that no FreeMoCap user has.

## Not repeated

- `skellytracker_version` does not identify the code. Record the commit.
- The OpenCV version changes a result. Record the packages of the skellytracker environment.
