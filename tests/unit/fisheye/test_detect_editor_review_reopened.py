"""Execute the shipped box editor JS: a save that reopened the set's review says so."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "src/fisheye/labeling/static/js/detect_editor.js"

HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const nodes = new Map(), errors = [];
function getNode(id) {
  if (!nodes.has(id)) nodes.set(id, {width:640, height:480, innerHTML:"", textContent:"", className:"", value:"",
    style:{}, dataset:{}, disabled:false, hidden:false, events:{},
    getContext: () => new Proxy({}, {get: () => () => {}}),
    addEventListener(type, handler) {this.events[type] = handler;}});
  return nodes.get(id);
}
const frame = {ok:true, frame_idx:7, row_idx:0, detections:input.empty ? [] : [{instance_key:"101", bbox_norm:[0.2,0.2,0.2,0.2], class_id:0}],
  detection_count:input.empty ? 0 : 1, status:{}, frame_image:{shape:[4,4], pixels:Buffer.alloc(16).toString("base64")},
  state:{position:0, total:2, target_token:"t0", summary:{}, current:{}}};
const context = vm.createContext({console, Number, Math, JSON, Uint8Array, Set, Map, Array, Object, String, Boolean,
  window:{PALETTE_DETECT_SESSION_ID:"test", addEventListener() {}, requestAnimationFrame:fn=>fn()},
  document:{getElementById:getNode, createElement:()=>getNode("made"), querySelectorAll:()=>[], addEventListener() {}},
  ImageData:class {constructor(w,h) {this.width=w;this.height=h;this.data=new Uint8Array(w*h*4);}},
  atob:v=>Buffer.from(v,"base64").toString("binary"),
  clearOperatorSupport() {}, showOperatorSupport:e=>errors.push(String(e && e.message || e)),
  readApiPayload:async r=>r.body, mutationStatusSuffix:()=>"", escapeSupportText:v=>String(v),
  createImageCanvasViewport:()=>({imageWidth:4,imageHeight:4,view:{scale:1,offsetX:0,offsetY:0},
    hasImage:()=>false, setImageData() {}, fit() {}, constrain() {}, drawImage() {}, drawCanvas() {},
    beginPan:()=>false, panMove:()=>false, endPan() {}, pointerEvent:e=>e,
    imageToCanvas:(x,y)=>[x,y], canvasPoint:e=>[e.x,e.y], canvasToImage:(x,y)=>[x,y]}),
  fetch:async (url)=>({ok:true, body:
    url.endsWith("/save") ? {ok:true, result:{action:"replace_detection_collection", ...input.result}, state:frame.state}
    : url.endsWith("/mark-negative") ? {ok:true, result:{action:"mark_negative_frame", frame_idx:7, ...input.result}, state:frame.state}
    : frame})});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"), context);
(async()=>{
  await new Promise(resolve=>setImmediate(resolve));
  await vm.runInContext(input.call, context);
  process.stdout.write(JSON.stringify({status:getNode("status").textContent, cls:getNode("status").className, errors}));
})().catch(e=>{console.error(e);process.exitCode=1;});
"""

REOPENED = {"state": "needs_review", "method": "reopened_by_box_edit", "frame_idx": 7,
            "added": 0, "updated": 1, "removed": 0, "frame_decision_changed": False}
NOTE = (" This box set was approved; the edit to frame 7 set its review back to needs_review."
        " It must be accepted again before it is used for training.")


def _run(call, result, empty=False):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute the browser editor regression")
    done = subprocess.run(
        [node, "-e", HARNESS, str(SCRIPT)], input=json.dumps({"call": call, "result": result, "empty": empty}),
        capture_output=True, text=True, timeout=20,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    out = json.loads(done.stdout)
    assert out["errors"] == [], out
    return out


@pytest.mark.parametrize("call, saved", [
    ("save(false)", "Saved replace_detection_collection."),
    ("markNegative()", "Marked frame 7 negative (subject outside dish)."),
])
def test_a_save_that_reopened_the_review_says_so(call, saved):
    # Mark negative is offered only on a frame with no boxes.
    out = _run(call, {"review_reopened": REOPENED}, empty=call.startswith("markNegative"))
    assert out["status"] == saved + NOTE and out["cls"] == "status error"


@pytest.mark.parametrize("result", [{}, {"review_reopened": None}, {"review_reopened": {"state": "approved"}}])
def test_any_other_save_reads_as_before(result):
    out = _run("save(false)", result)
    assert out["status"] == "Saved replace_detection_collection." and out["cls"] == "status"
