"""Frame-provider adapters for the existing clipped-training materializer."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fisheye.utils.create_clipped_training_zarr import (
    materialize_training_frame_selection,
)


def _decode_luma(video_path, indices):
    from fisheye.utils.regenerate_training_crops_pynvvc import IndexedCropFrameReader

    reader = IndexedCropFrameReader(video_path)
    try:
        return {
            int(index): reader.read_frame(int(index)) for index in sorted(set(indices))
        }
    finally:
        reader.close()


def copy_selected_full_frames(source, destination, mask_rows):
    root = source["root"]
    source_path = Path(source["identity"]["path"])
    source_frames = np.unique(source["frames"][mask_rows])
    source_raw = root.get("raw_video")
    images = source_raw.get("images_full") if source_raw is not None else None
    if images is not None:
        if images.dtype != np.uint8 or images.ndim != 3:
            raise ValueError("Source full frames are not rank-3 uint8")
        original = np.asarray(source_raw["original_frame_indices"][:], dtype=np.int64)
        if original.shape != (images.shape[0],):
            raise ValueError(
                "Source full-frame identity does not cover all stored frames"
            )
        from fisheye.shared.frame_domains import FrameDomain, FrameDomains

        domains = FrameDomains(root=root)
        crop = source["crop"]
        identity_name = next(
            (
                name
                for name in ("source_acquisition_frame_index", "source_frame_indices")
                if name in crop
            ),
            None,
        )
        if identity_name is not None:
            # The existing acquisition-crop training writer persists acquisition
            # frames in both frame_indices and source_frame_indices. Resolve the
            # stored image row using the shared explicit frame-domain mapping.
            crop_rows = source["crop_rows"][mask_rows]
            acquired = np.asarray(crop[identity_name].oindex[crop_rows], dtype=np.int64)
            mapping = {}
            for source_frame, acquisition_frame in zip(
                source["frames"][mask_rows], acquired
            ):
                previous = mapping.setdefault(int(source_frame), int(acquisition_frame))
                if previous != int(acquisition_frame):
                    raise ValueError(
                        "One source frame maps to conflicting acquisition identities"
                    )
            acquisition = np.asarray(
                [mapping[int(i)] for i in source_frames], dtype=np.int64
            )
            stored_frames = domains.convert(
                acquisition, FrameDomain.ACQUISITION, FrameDomain.STORED_ZARR
            )
            identity_policy = (
                f"crop_runs/{source['identity']['crop_run']}/{identity_name}"
            )
        else:
            stored_frames = source_frames
            acquisition = domains.convert(
                stored_frames, FrameDomain.STORED_ZARR, FrameDomain.ACQUISITION
            )
            identity_policy = "legacy_training_stored_frame_indices"
        if stored_frames.max() >= images.shape[0] or stored_frames.min() < 0:
            raise ValueError("Source crop frames exceed materialized full-frame axis")
        if not np.array_equal(original[stored_frames], acquisition):
            raise ValueError(
                "Explicit full-frame mapping conflicts with original frame identities"
            )
        by_acquisition = {
            int(acq): int(local) for acq, local in zip(acquisition, stored_frames)
        }
        if len(by_acquisition) != len(source_frames):
            raise ValueError(
                "Selected full-frame acquisition identities are not unique"
            )
        video_path = source_raw.attrs.get("source_video_path") or root.attrs.get(
            "source_video_path"
        )
        if not video_path:
            raise ValueError("Source full-frame video reference is missing")
        selected = pa.table(
            {
                "sample_index": np.arange(len(source_frames), dtype=np.int64),
                "parent_frame_index": acquisition,
                "video_path": [str(video_path)] * len(source_frames),
                "clip_local_frame_index": acquisition,
                "source_zarr_frame_index": stored_frames,
            }
        )

        def frame_decoder(path, indices):
            if str(path) != str(video_path):
                raise ValueError(
                    "Unexpected video reference for materialized frame source"
                )
            return {int(i): np.asarray(images[by_acquisition[int(i)]]) for i in indices}

        contract = {
            "schema": "palette.byte_exact_training_frame_copy.v1",
            "source_zarr": str(source_path),
            "source_array": "raw_video/images_full",
            "source_attrs": dict(source_raw.attrs),
            "dtype": "uint8",
            "operation": "copy_stored_pixels_without_conversion",
        }
        frame_shape = tuple(images.shape[1:])
        provenance = {
            "provider": "source_training_images_full",
            "source_zarr": str(source_path),
            "source_zarr_frame_indices": stored_frames.tolist(),
            "source_frame_identity_policy": identity_policy,
        }
    else:
        index_path = root.attrs.get("recording_frame_index_path")
        if not index_path:
            raise ValueError(
                "Full-frame export requires recorded frame-index provenance"
            )
        index_path = Path(index_path)
        selected = pq.read_table(
            index_path, filters=[("parent_frame_index", "in", source_frames.tolist())]
        )
        selected = selected.sort_by([("parent_frame_index", "ascending")])
        if not np.array_equal(selected["parent_frame_index"].to_numpy(), source_frames):
            raise ValueError(
                "Recording frame index does not exactly cover selected frames"
            )
        if any(not Path(p).exists() for p in set(selected["video_path"].to_pylist())):
            raise FileNotFoundError("Selected source full-frame video is missing")
        selected = selected.append_column(
            "sample_index", pa.array(np.arange(len(source_frames), dtype=np.int64))
        )
        frame_decoder = _decode_luma
        from fisheye.utils.import_sampled_training_pynvvc import (
            _raw_video_pixel_contract,
        )

        contract = _raw_video_pixel_contract()
        bound = source["bound"]
        if bound is None:
            raise ValueError(
                "Recording full-frame decode requires admitted source dimensions"
            )
        frame_shape = (bound.source_height, bound.source_width)
        provenance = {
            "provider": "recording_frame_index_pynvvc_luma",
            "frame_index_path": str(index_path),
            "source_zarr": str(source_path),
        }
    result = materialize_training_frame_selection(
        destination,
        selected,
        frame_shape=frame_shape,
        frame_decoder=frame_decoder,
        pixel_contract=contract,
        source_description=provenance,
    )
    destination_path = Path(destination.store.root)
    pq.write_table(selected, destination_path / "source_frame_index.parquet")
    destination.attrs["source_frame_index_path"] = "source_frame_index.parquet"
    destination["raw_video"].attrs[
        "source_frame_index_path"
    ] = "source_frame_index.parquet"
    if images is not None and "timestamps" in source_raw:
        destination["raw_video"].create_array(
            "timestamps",
            data=np.asarray(source_raw["timestamps"].oindex[stored_frames]),
        )
    local_frames = np.searchsorted(source_frames, source["frames"][mask_rows])
    return np.asarray(local_frames, dtype=np.int64), result
