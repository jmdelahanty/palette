# Palette cluster image

One container image for Palette cluster jobs, so a job's software no longer depends on a conda
environment under `$HOME` or on a checkout on `/groups`.

Status: first build, 2026-12-01. Verified on `delahantyj-ws1` (RTX A6000) only. It has not run
on the cluster yet, and no launcher uses it.

## What is in it

Two layers, built with rootless podman:

- `palette-env` (`Containerfile.env`, about 7.9 GB): Python 3.11.14 on Debian bookworm, every
  third-party package from `requirements.lock`, and `git`, `rsync`, `ffmpeg` and `ffprobe` from
  apt (FFmpeg 5.1). Rebuilt only when the lock changes.
- `palette` (`Containerfile`): `palette-env` plus `src/`, `scripts/`, `workflows/`, `configs/`
  and `pyproject.toml` from one commit, taken with `git archive` into `/opt/palette`. There is
  no `.git` in the image.

`PALETTE_PYTHON=/usr/local/bin/python`, `PALETTE_REPO=/opt/palette` and
`PYTHONPATH=/opt/palette/src` are set, so `/opt/palette/scripts/py` works unchanged.

## Versions

`requirements.in` pins what ws1's `palette-py311` imports, which is what 12 of the 13 registered
training runs used (torch 2.6.0+cu124, ultralytics 8.3.214). Package metadata in that
environment is not reliable: it reports torch 2.7.1 while `import torch` gives 2.6.0+cu124.

Differences from ws1, all deliberate:

- `pydantic` is 2.12.5, not 2.12.1. 2.12.1 depends on `pydantic-core` 2.41.3, which was yanked
  from PyPI.
- `opencv-python-headless` 4.12.0.88 is the only `cv2`. Ultralytics also asks for
  `opencv-python`; the lock omits it (`--no-emit-package`) and the image installs with
  `--no-deps`.
- Left out: `decord`, `cupy`, `kvikio`, `cucim`, `megabouts`, `tensorrt`, `kornia`,
  `connected-components-3d`, `pynvml`, `snakemake`. Palette imports all of these optionally.
  Code paths that need one of them fall back or fail; see "Known gaps".

## Identity

`/opt/palette/IDENTITY.json` is written at build time:

```json
{"schema": "palette.image_identity.v1", "palette_commit": "...", "env_lock_sha256": "...",
 "env_image_digest": "sha256:...", "build_time": "..."}
```

The OCI manifest digest of `palette` is the primary identity. A `.sif` is derived from it; record
the `.sif` sha256 as well when a job runs under Apptainer. Record package versions from the
imported modules, not from package metadata.

`fisheye.shared.run_provenance` (schema `palette.run_provenance.v1`) and
`system_metadata.get_git_info` (stage provenance) both read this file:

- The file is `$PALETTE_IMAGE_IDENTITY` if set, otherwise `IDENTITY.json` beside `src/`. It is
  accepted only with this schema and a 40-character lowercase hex `palette_commit`.
- A source tree with `.git` never reads it; git answers there as before.
- When it is accepted, git is not consulted for Palette's own code, not even in the working
  directory. A job's working directory is often a bound `/groups` path inside an unrelated
  checkout, and that checkout's commit is not Palette's.
- A caller that asks about another directory (outside `/opt/palette`, or a repository nested
  below it) still gets git's answer for that directory.

What is recorded in the image:

- Run provenance: `git_sha` is `palette_commit`, `git_dirty` is false, and `code_identity_source`
  is `image_identity` (it is `git` when git answered).
- `get_git_info`: `commit_hash` is `palette_commit`, `short_hash` its first 8 characters,
  `is_dirty` false, `dirty_files` empty, `top_level` `/opt/palette`, and `code_identity_source`
  `image_identity`. An image has no branch and no remote, so `branch` is `DETACHED` and
  `remote_url` is `unknown`, the strings this function already uses for "no value".
- A top-level `container` block in run provenance: `runtime`, `image_path`, `image_identity` and
  `declared`. `declared.values` holds `PALETTE_IMAGE_SHA256`, `PALETTE_IMAGE_DIGEST`,
  `PALETTE_IMAGE_REF` and `PALETTE_CONTAINER_RUNTIME_VERSION` as the launcher set them. They are
  not verified inside the container, and the `.sif` is not hashed there.
- `system.environment` gains `environment_identity` (`image:<first 12 of env_lock_sha256>` in the
  image, the name of `sys.prefix` elsewhere), `imported_versions` (`__version__` of core modules
  the process had already imported) and `duplicate_distribution_records`.

## Build

On ws1, from this directory. Needs podman with a subuid range, and apptainer.

```sh
./build.sh lock                         # only after editing requirements.in
./build.sh env                          # localhost/palette-env:<lock sha12>
./build.sh code <palette checkout> <commit>   # localhost/palette:<commit12> and palette-<commit12>.sif
```

`lock` resolves inside the base image and installs nothing on the host. Built `.sif` files go
to `/groups/johnson/johnsonlab/jeremy/images/palette/`, each with a small manifest JSON.

## Run

```sh
apptainer exec --nv --cleanenv --no-home \
    -B /groups/johnson -B /scratch/$USER/$LSB_JOBID:/scratchtmp \
    --env YOLO_CONFIG_DIR=/scratchtmp/yolo,MPLCONFIGDIR=/scratchtmp/mpl \
    /groups/johnson/johnsonlab/jeremy/images/palette/palette-<commit12>.sif \
    /opt/palette/scripts/py -m fisheye.<module> ...
```

The image is read-only. `YOLO_CONFIG_DIR` and `MPLCONFIGDIR` must point at existing writable
directories, otherwise Ultralytics falls back to `/tmp/Ultralytics`.

## Verified on ws1 (image at f8cc0ff5)

- `torch.cuda.is_available()` is true; a convolution under autocast runs on the GPU; cuDNN 9.1.0.
- `PyNvVideoCodec` 2.1.0 loads and `PynvvcLumaRgbReader` decodes.
- `--help` works for `run_citrus_session_import`, `run_clipped_detection_work_unit`,
  `cluster.lsf.task_group`, `detection.detect_yolo` and `tracking.crop`.
- The first 20 frames of one 4512x4512 HEVC recording decode to identical bytes in the image and
  in ws1's `palette-py311`, for both `cv2.VideoCapture` and `PynvvcLumaRgbReader`.

## Known gaps

- Not run on a cluster node: L4, A100 and H100 drivers, Kerberos NFS inside the container, and
  the RHEL 10 `rhel10` queue are all untested.
- Shell launchers that re-check `git rev-parse HEAD` on the node will not work in the image;
  `IDENTITY.json` is the replacement. Run provenance and `get_git_info` read it (see
  "Identity"); no launcher does yet.
- Code that calls `git` itself still fails in the image: the `_git_identity()` helpers in
  `diagnostics/*_candidate_execution.py`, `utils/materialize_eye_gaze_prerequisite_cohort.py` and
  `shared/zarr/refined_detection_profile_canary.py`.
- `analysis_workflows/validated_behavior_source_admission.py` accepts a `palette_git` block with
  exactly the seven git keys. A report written in the image has an eighth,
  `code_identity_source`, and is refused until that validator is changed on purpose.
- `tracking/crop.py` GPU crop decode, GPU live ROI reads in `shared/crop_image_source.py`, and
  `refinement/regenerate_interpolated_crops.py` need `decord`. Without it the first falls back to
  OpenCV on the CPU. On a `color_range=tv` recording OpenCV does not return raw luma (max
  difference 20 against PyNvVideoCodec luma), so that fallback changes crop pixels.
- `scripts/validate_cluster_palette_env.sh` imports `decord` unguarded and fails against this image.
- The apt `ffmpeg` has not been checked against the three jobs that call `ffmpeg` itself (review
  proxy videos, keyframe median background, Orange-style clips).
- No registry yet. csub's podman backend needs the OCI image pushed to one.
