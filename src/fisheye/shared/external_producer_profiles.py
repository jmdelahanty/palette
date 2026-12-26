"""Producer profiles: what an Orange version outside the sealed route writes.

A recording made with another Orange version carries a video and a frame
table and does not name its producer. A profile states, for one such version,
the files it writes per camera, the exact frame-table header and what each
column means, with the source it was read from. The person who starts an
import chooses the profile; Palette records it as chosen, not as proven, and
checks what it can (file names, header, how ``timestamp_sys`` behaves).

A different Orange version gets its own profile, read from its own source.
There is no default profile and no guessing.

The profile also owns what a published frame clock states about each
timestamp column (``ProducerClockSurface``). The clock owner
(``shared/acquisition_frame_clock.py``) copies those statements for a
recording of this class; it never applies the lab Orange's fixed statements
to it and never infers a meaning from the values.

Design: docs/design/2026-12-24-external-orange-intake (sections 2 and 5).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping

# 2001-09-09T01:46:40Z in nanoseconds since 1970. A host timestamp below this
# cannot be a date in the life of any Orange version: it is a counter (time
# since start-up). One above it is a wall-clock date.
EARLIEST_PLAUSIBLE_WALL_CLOCK_NS = 10**18

# The recording does not name its producer, so a profile is never proven.
PROFILE_SELECTION = "chosen_by_the_person_starting_the_import_not_proven"


@dataclass(frozen=True)
class ProducerColumn:
    """One frame-table column: its name and what the producer's code writes."""

    name: str
    meaning: str
    source: str
    # What every row holds in this column. The producer writes each column of
    # each row, so a blank or a value of another kind means another producer.
    value: str = "integer"


@dataclass(frozen=True)
class ProducerClockSurface:
    """What a published frame clock states about one timestamp column.

    The fields are the ones the frame-clock record states for a surface; the
    record's validator requires clock_domain, unit, time_reference_kind,
    origin, timescale and semantic_status of every surface. Each value must be
    true of the producer's code at the profile's commit.
    """

    source_field: str
    source_api: str
    producer: str
    clock_role: str
    clock_domain: str
    unit: str
    time_reference_kind: str
    origin: str
    timescale: str
    semantic_status: str
    # False: the clock publishes no value of this column. Every row of the
    # surface is marked not valid and the values stay in the source file.
    values_published: bool
    # Where the producer's code reads the value.
    source: str
    orange_transformation: str | None = None
    capture_point: str | None = None

    def statement(self) -> dict[str, str]:
        """The surface statement, as the frame-clock record carries it."""

        stated = {
            "source_field": self.source_field,
            "source_api": self.source_api,
            "producer": self.producer,
            "orange_transformation": self.orange_transformation,
            "capture_point": self.capture_point,
            "clock_role": self.clock_role,
            "clock_domain": self.clock_domain,
            "unit": self.unit,
            "time_reference_kind": self.time_reference_kind,
            "origin": self.origin,
            "timescale": self.timescale,
            "semantic_status": self.semantic_status,
        }
        return {name: value for name, value in stated.items() if value is not None}

    def to_json(self) -> dict[str, Any]:
        return {
            **self.statement(),
            "values_published": self.values_published,
            "source": self.source,
        }


@dataclass(frozen=True)
class ExternalProducerProfile:
    """What one Orange version writes for each camera of a recording."""

    profile_id: str
    source_repository: str
    source_branch: str
    source_commit: str
    # Per-camera files, as ``<prefix><camera serial><suffix>`` in one folder.
    file_prefix: str
    video_suffix: str
    frame_table_suffix: str
    keyframe_suffix: str
    frame_table_header: tuple[str, ...]
    columns: tuple[ProducerColumn, ...]
    # ``timestamp_sys`` is a counter since start-up in this producer: present
    # in every row, never negative, never decreasing, and every value below
    # this bound. A value at or above it is a date and the folder was not
    # written by this producer.
    system_timestamp_exclusive_max_ns: int
    # The nominal frame period is 1 / the video's frame rate. A camera
    # timestamp step outside nominal * (1 +/- this) is a dropped or repeated
    # frame at the camera.
    camera_step_tolerance_fraction: float
    # The median camera step must lie within nominal * (1 +/- this): the
    # camera ran at the rate the video states.
    camera_rate_tolerance_fraction: float
    # What a published frame clock states about ``timestamp`` and about
    # ``timestamp_sys`` for a recording of this producer.
    camera_timestamp_clock: ProducerClockSurface
    system_timestamp_clock: ProducerClockSurface

    @property
    def video_name_pattern(self) -> re.Pattern[str]:
        return re.compile(
            rf"{re.escape(self.file_prefix)}(?P<serial>[0-9A-Za-z-]+){re.escape(self.video_suffix)}"
        )

    def video_name(self, serial: str) -> str:
        return f"{self.file_prefix}{serial}{self.video_suffix}"

    def frame_table_name(self, serial: str) -> str:
        return f"{self.file_prefix}{serial}{self.frame_table_suffix}"

    def keyframe_name(self, serial: str) -> str:
        return f"{self.file_prefix}{serial}{self.keyframe_suffix}"

    def to_json(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "source_repository": self.source_repository,
            "source_branch": self.source_branch,
            "source_commit": self.source_commit,
            "selection": PROFILE_SELECTION,
            "frame_table_header": list(self.frame_table_header),
            "columns": [
                {
                    "name": column.name, "value": column.value,
                    "meaning": column.meaning, "source": column.source,
                }
                for column in self.columns
            ],
            "rules": {
                "camera_serial_pattern": "[0-9A-Za-z-]+",
                "system_timestamp_exclusive_max_ns": self.system_timestamp_exclusive_max_ns,
                "camera_step_tolerance_fraction": self.camera_step_tolerance_fraction,
                "camera_rate_tolerance_fraction": self.camera_rate_tolerance_fraction,
            },
            "frame_clock": {
                "camera_timestamp_ns": self.camera_timestamp_clock.to_json(),
                "system_timestamp_ns": self.system_timestamp_clock.to_json(),
            },
        }


# Read from branch rob_minimal of moments-behavior/orange at the commit below
# (JohnsonLabJanelia/orange has the same branch head). File names and header:
# src/gpu_video_encoder.cpp:53-108. Column values: src/video_capture.cpp.
ORANGE_ROB_MINIMAL_V1 = ExternalProducerProfile(
    profile_id="orange_rob_minimal_v1",
    source_repository="moments-behavior/orange",
    source_branch="rob_minimal",
    source_commit="34d0021260ce8ef690004f34bd078de2e7ee7a33",
    file_prefix="Cam",
    video_suffix=".mp4",
    frame_table_suffix="_meta.csv",
    keyframe_suffix="_keyframe.csv",
    frame_table_header=("frame_id", "timestamp", "timestamp_sys", "ptp_offset"),
    columns=(
        ProducerColumn(
            name="frame_id",
            meaning=(
                "count of frames Orange received from the camera, from 0; not the "
                "camera's own frame number. A gap means the encoder queue refused a frame."
            ),
            source="src/video_capture.cpp:281",
        ),
        ProducerColumn(
            name="timestamp",
            meaning="the camera's timestamp for the frame, in nanoseconds; epoch not established",
            source="src/video_capture.cpp:280",
        ),
        ProducerColumn(
            name="timestamp_sys",
            meaning=(
                "clock_gettime(CLOCK_MONOTONIC_RAW) on the recording computer, in "
                "nanoseconds since it started; not a date"
            ),
            source="src/video_capture.cpp:245-247",
        ),
        ProducerColumn(
            name="ptp_offset",
            meaning="the camera's PtpOffset, read after each frame, in nanoseconds",
            source="src/video_capture.cpp:237-238",
        ),
    ),
    system_timestamp_exclusive_max_ns=EARLIEST_PLAUSIBLE_WALL_CLOCK_NS,
    camera_step_tolerance_fraction=0.5,
    camera_rate_tolerance_fraction=0.01,
    # The camera's frame timestamp (Emergent::CEmergentFrame.timestamp), handed
    # to the encoder and written unchanged. Nothing in the recording says which
    # epoch or time scale the camera kept, so this is the statement Palette
    # already makes for a camera clock whose epoch it cannot show.
    camera_timestamp_clock=ProducerClockSurface(
        source_field="timestamp",
        source_api="Emergent::CEmergentFrame.timestamp",
        producer="camera_firmware_via_emergent_esdk",
        orange_transformation="none",
        clock_role="camera_embedded_frame_time",
        clock_domain="camera_hardware_clock",
        unit="nanosecond",
        time_reference_kind="device_defined_unknown_epoch",
        origin="unspecified",
        timescale="unspecified",
        semantic_status="producer_passthrough_epoch_not_established",
        values_published=True,
        source="src/video_capture.cpp:234-235, 280",
    ),
    # A counter since the recording computer started, not a date. The frame
    # clock publishes none of its values (design section 5, decided
    # 2026-12-24): they stay in the frame table, which is kept with its
    # checksum.
    system_timestamp_clock=ProducerClockSurface(
        source_field="timestamp_sys",
        source_api="clock_gettime(CLOCK_MONOTONIC_RAW)",
        producer="orange_acquisition_thread",
        capture_point="after_EVT_CameraGetFrame_returns_and_the_PtpOffset_read",
        clock_role="host_monotonic_counter",
        clock_domain="host_CLOCK_MONOTONIC_RAW",
        unit="nanosecond",
        time_reference_kind="elapsed_time_since_host_start_up",
        origin="host_start_up_instant_not_recorded",
        timescale="none_not_a_calendar_time",
        semantic_status="producer_profile_declared_values_not_published",
        values_published=False,
        source="src/video_capture.cpp:245-247",
    ),
)

PRODUCER_PROFILES: Mapping[str, ExternalProducerProfile] = {
    ORANGE_ROB_MINIMAL_V1.profile_id: ORANGE_ROB_MINIMAL_V1,
}


class UnknownProducerProfile(ValueError):
    """No profile of that name: there is no intake without one."""


def producer_profile(profile_id: str) -> ExternalProducerProfile:
    try:
        return PRODUCER_PROFILES[profile_id]
    except KeyError:
        known = ", ".join(sorted(PRODUCER_PROFILES))
        raise UnknownProducerProfile(
            f"unknown producer profile {profile_id!r}; known profiles: {known}"
        ) from None


__all__ = [
    "EARLIEST_PLAUSIBLE_WALL_CLOCK_NS",
    "ExternalProducerProfile",
    "ORANGE_ROB_MINIMAL_V1",
    "PRODUCER_PROFILES",
    "PROFILE_SELECTION",
    "ProducerClockSurface",
    "ProducerColumn",
    "UnknownProducerProfile",
    "producer_profile",
]
