"""Names of the ``external_intake`` record of an external recording.

``fisheye.intake.external_import`` writes one record of what it took in onto
the analysis Zarr root of every recording it imports
(docs/design/2026-12-24-external-orange-intake, sections 3 and 11). This
module holds the names and the fixed values a reader of that record needs,
and nothing else, so that a module that may not import ``fisheye.intake``
(the registry's import verifier, the training base step) can read the record.
The importer takes the names from here; no stored value differs from what
rollout step 3 wrote.

The record is trusted only through the import receipt. A reader must find
``canonical_json_sha256(record)`` equal to ``producer.config_sha256`` of the
recording's published import receipt, and that receipt's producer id must be
the external importer's (``EXTERNAL_RECORDING_IMPORT_PRODUCER_ID`` in
``fisheye.shared.recording_import_receipt``). The root attribute alone proves
nothing: anything that can write the store can write an attribute.
"""

from __future__ import annotations

# The root attribute that holds the record, and the record's ``schema_id``.
EXTERNAL_INTAKE_RECORD_ATTR = "external_intake"
EXTERNAL_INTAKE_RECORD_SCHEMA = "palette.external_intake_record.v1"

# The recording manifest field that links the cameras of one delivered folder
# (design section 4). The record's ``delivery`` entry equals it.
EXTERNAL_DELIVERY_ATTR = "external_delivery"

# ``record["pixels"]["chroma"]``: how the two chroma planes were measured
# (``method``), and the rule the import applied to the measurement. Every
# sample of both planes must lie within the tolerance of the neutral value;
# then the video holds no colour, which is what the producer profile's
# monochrome pixel contract requires.
EXTERNAL_CHROMA_METHOD = "ffmpeg_rawvideo_native_chroma_planes_v1"
EXTERNAL_CHROMA_NEUTRAL_VALUE = 128
EXTERNAL_CHROMA_NEUTRAL_TOLERANCE = 0

# ``origin`` of a fact in the record (and in the inspection document) that
# Palette measured from the bytes, as opposed to one read from a source file
# or stored as missing.
EXTERNAL_ORIGIN_MEASURED = "measured_by_palette"

# The manifest field and root attribute that say where the recording context
# (behavior / free / free) came from, and the value the external route writes:
# the producer declared nothing, so the context is the route's default.
EXTERNAL_RECORDING_CONTEXT_ORIGIN_ATTR = "recording_context_origin"
EXTERNAL_ROUTE_DEFAULT_ORIGIN = "external_route_default_not_declared"

__all__ = [
    "EXTERNAL_CHROMA_METHOD",
    "EXTERNAL_CHROMA_NEUTRAL_TOLERANCE",
    "EXTERNAL_CHROMA_NEUTRAL_VALUE",
    "EXTERNAL_DELIVERY_ATTR",
    "EXTERNAL_INTAKE_RECORD_ATTR",
    "EXTERNAL_INTAKE_RECORD_SCHEMA",
    "EXTERNAL_ORIGIN_MEASURED",
    "EXTERNAL_RECORDING_CONTEXT_ORIGIN_ATTR",
    "EXTERNAL_ROUTE_DEFAULT_ORIGIN",
]
