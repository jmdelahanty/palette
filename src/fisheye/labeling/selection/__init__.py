"""Choose which rows labelers see, and record why each row was chosen.

The picking mechanics live in ``fisheye.shared.review_row_selection``. This
package reads the stored signals for each label type and writes the selection
record. Design: ``docs/design/2026-12-09-labeling-prioritization/README.md``.
"""
