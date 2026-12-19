"""Image display contrast/brightness is display-only.

Runs the shipped canvas viewport script under Node: the adjustment changes only
the surface drawn on screen, never the decoded pixels the editor keeps, and the
editor pages carry and wire the controls.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from fisheye.labeling import web_session_renderers as renderers

ROOT = Path(__file__).resolve().parents[3]
VIEWPORT_JS = ROOT / "src/fisheye/labeling/static/js/image_canvas_viewport.js"
JS_ROOT = VIEWPORT_JS.parent

HARNESS = r"""
const fs = require("fs"), vm = require("vm"), assert = require("assert");
class ImageData { constructor(w, h) { this.width = w; this.height = h; this.data = new Uint8ClampedArray(w * h * 4); } }
const drawn = [];
function surface() {
  const target = {width: 0, height: 0, pixels: null, style: {}, events: {}};
  const ctx = {
    putImageData(image) { target.pixels = Uint8ClampedArray.from(image.data); },
    drawImage(source) { drawn.push(source); },
    clearRect() {},
  };
  target.getContext = () => ctx;
  target.addEventListener = (type, handler) => { target.events[type] = handler; };
  return target;
}
const nodes = new Map();
function element(id) {
  if (!nodes.has(id)) nodes.set(id, {id, value: "", textContent: "", events: {}, blurred: 0,
    addEventListener(type, handler) { this.events[type] = handler; }, blur() { this.blurred += 1; }});
  return nodes.get(id);
}
const store = new Map();
const context = vm.createContext({
  Math, Number, JSON, String, Uint8ClampedArray, ImageData,
  document: {createElement: surface, getElementById: (id) => element(id)},
  window: {localStorage: {getItem: (k) => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, v)}},
});
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), context);
const run = (code) => vm.runInContext(code, context);
const results = {};

// Lookup table: contrast around mid-grey, then brightness, clamped.
const lut = (adjust) => Array.from(run(`imageDisplayLookupTable(${JSON.stringify(adjust)})`));
results.lut_c2 = [0, 100, 128, 200].map((v) => lut({contrast: 2, brightness: 0})[v]);
results.lut_b20 = [0, 128, 250].map((v) => lut({contrast: 1, brightness: 20})[v]);
results.lut_identity = lut({}).every((value, index) => value === index);
results.normalized = run(`[normalizeImageDisplayAdjust({contrast: 99, brightness: -500}),
  normalizeImageDisplayAdjust({contrast: "x", brightness: null})]`);

// Viewport: the drawn surface changes, the stored pixels do not.
const canvas = surface();
let redraws = 0;
context.canvas = canvas;
context.onDraw = () => { redraws += 1; };
const viewport = run("createImageCanvasViewport(canvas, () => onDraw())");
const image = new ImageData(2, 1);
image.data.set([100, 100, 100, 255, 200, 50, 128, 255]);
const original = Array.from(image.data);
viewport.setImageData(image);
viewport.drawImage();
results.identity_draws_stored_surface = drawn.at(-1) === viewport.imageSurface;
viewport.setDisplayAdjust({contrast: 2, brightness: 10});
results.redraws_after_adjust = redraws;
viewport.drawImage();
const shown = drawn.at(-1);
results.adjusted_draws_other_surface = shown !== viewport.imageSurface;
results.shown_pixels = Array.from(shown.pixels);
results.stored_pixels_unchanged = Array.from(viewport.imageSurface.pixels).join() === original.join();
results.source_imagedata_unchanged = Array.from(image.data).join() === original.join();
const next = new ImageData(2, 1);
next.data.set([128, 128, 128, 255, 0, 0, 0, 255]);
viewport.setImageData(next);
viewport.drawImage();
results.next_row_keeps_adjust = Array.from(drawn.at(-1).pixels);
results.adjust_reported = viewport.displayAdjust;

// Controls: load the saved setting, apply input, persist, reset.
store.set("palette.labeling.imageDisplay.v1", JSON.stringify({contrast: 1.5, brightness: -20}));
const viewport2 = run("createImageCanvasViewport(canvas, () => onDraw())");
run("attachImageDisplayControls")(viewport2);
results.loaded = viewport2.displayAdjust;
results.loaded_labels = [element("image-contrast-label").textContent, element("image-brightness-label").textContent];
element("image-contrast").value = "3";
element("image-brightness").value = "5";
element("image-contrast").events.input();
results.after_input = viewport2.displayAdjust;
results.stored_after_input = JSON.parse(store.get("palette.labeling.imageDisplay.v1"));
element("image-contrast").events.pointerup({currentTarget: element("image-contrast")});
results.blurred = element("image-contrast").blurred;
element("image-display-reset").events.click();
results.after_reset = viewport2.displayAdjust;
results.inputs_after_reset = [element("image-contrast").value, element("image-brightness").value];
console.log(JSON.stringify(results));
"""


@pytest.fixture(scope="module")
def results():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to run the shipped viewport script")
    completed = subprocess.run(
        [node, "-e", HARNESS, str(VIEWPORT_JS)], capture_output=True, text=True, timeout=60, check=False
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_lookup_table_scales_around_mid_grey_and_clamps(results):
    assert results["lut_c2"] == [0, 72, 128, 255]
    assert results["lut_b20"] == [20, 148, 255]
    assert results["lut_identity"] is True
    assert results["normalized"] == [{"contrast": 4, "brightness": -100}, {"contrast": 1, "brightness": 0}]


def test_adjustment_changes_only_the_drawn_surface(results):
    assert results["identity_draws_stored_surface"] is True
    assert results["redraws_after_adjust"] == 1
    assert results["adjusted_draws_other_surface"] is True
    # (v - 128) * 2 + 128 + 10, clamped; alpha untouched.
    assert results["shown_pixels"] == [82, 82, 82, 255, 255, 0, 138, 255]
    assert results["stored_pixels_unchanged"] is True
    assert results["source_imagedata_unchanged"] is True


def test_adjustment_carries_to_the_next_row(results):
    assert results["next_row_keeps_adjust"] == [138, 138, 138, 255, 0, 0, 0, 255]
    assert results["adjust_reported"] == {"contrast": 2, "brightness": 10}


def test_controls_load_apply_persist_and_reset(results):
    assert results["loaded"] == {"contrast": 1.5, "brightness": -20}
    assert results["loaded_labels"] == ["1.50×", "-20"]
    assert results["after_input"] == {"contrast": 3, "brightness": 5}
    assert results["stored_after_input"] == {"contrast": 3, "brightness": 5}
    assert results["blurred"] == 1
    assert results["after_reset"] == {"contrast": 1, "brightness": 0}
    assert results["inputs_after_reset"] == ["1", "0"]


EDITOR_PAGES = {
    "keypoints": ("_keypoint_session_html", "keypoint_editor.js"),
    "subject_mask_component": ("_subject_mask_session_html", "subject_mask_editor.js"),
    "detect_training": ("_detect_session_html", "detect_editor.js"),
}


@pytest.mark.parametrize("kind", sorted(EDITOR_PAGES))
def test_image_editor_pages_carry_and_wire_the_controls(kind):
    renderer, editor_js = EDITOR_PAGES[kind]
    html = getattr(renderers, renderer)({
        "session_id": "sess-1", "task_id": "task-1", "recording_id": "rec-1", "user": "alice",
        "title": "Review", "expires_at_utc": "2026-09-30T00:00:00Z", "workflow_kind": kind,
    }).decode("utf-8")
    for element_id in ("image-contrast", "image-brightness", "image-display-reset"):
        assert f'id="{element_id}"' in html
    assert "function attachImageDisplayControls(" in html
    assert "attachImageDisplayControls(viewport)" in (JS_ROOT / editor_js).read_text()
