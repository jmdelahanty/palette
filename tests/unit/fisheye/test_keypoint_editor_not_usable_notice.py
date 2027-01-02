"""Execute the shipped editor JS: a save the server reports as not usable says so."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "src/fisheye/labeling/static/js/keypoint_editor.js"
MESSAGE = (
    "This row was saved as not usable: fewer than two points are placed. A row with a point "
    "marked not visible needs at least two placed points to be used for training. "
    "Place another point, or leave the row not usable."
)

HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const nodes = new Map(), requests = [], errors = [];
function getNode(id) {
  if (!nodes.has(id)) nodes.set(id, {width:640, height:640, innerHTML:"", textContent:"", className:"", events:{},
    getContext: () => new Proxy({}, {get: () => () => {}}),
    addEventListener(type, handler) {this.events[type] = handler;}});
  return nodes.get(id);
}
const row = (roi) => ({ok:true, roi_idx:roi, frame_idx:15 + roi, labels:["snout","eye"],
  frame_index_domain:"acquisition", points:[[30,40],[50,60]],
  not_visible_supported:true, not_visible:[],
  roi_image:{shape:[128,128], pixels:Buffer.alloc(128*128).toString("base64")},
  state:{position:roi,total:2,refined_run:"seed",save_mode:input.save_mode,target_token:"t" + roi,
    checkpoint_save_supported:input.save_mode === "checkpoint_v1",
    unapplied_session_edit_count:1}});
const context = vm.createContext({console, Number, Math, JSON, Uint8Array, Set,
  window:{PALETTE_KEYPOINT_SESSION_ID:"test", addEventListener() {}},
  document:{getElementById:getNode},
  ImageData:class {constructor(w,h) {this.width=w;this.height=h;this.data=new Uint8Array(w*h*4);}},
  atob:v=>Buffer.from(v,"base64").toString("binary"),
  clearOperatorSupport() {}, showOperatorSupport:e=>errors.push(e.message),
  readApiPayload:async r=>r.body, mutationStatusSuffix:()=>"",
  createImageCanvasViewport:()=>({imageWidth:128,imageHeight:128,view:{scale:1},
    hasImage:()=>false, setImageData() {}, fit() {}, constrain() {},
    beginPan:()=>false, panMove:()=>false, endPan() {},
    canvasPoint:e=>[e.x,e.y],canvasToImage:(x,y)=>[x,y]}),
  fetch:async (url, options={})=>{requests.push({url,...options});
    if (!url.endsWith("/save")) return {ok:true, body:row(0)};
    const advance = JSON.parse(options.body).advance;
    const next = row(advance ? 1 : 0);
    return {ok:true, body:{ok:true, result:input.result, roi:advance ? next : undefined, state:next.state}};}});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"), context);
(async()=>{
  await new Promise(resolve=>setImmediate(resolve));
  await vm.runInContext("save(" + (input.advance ? "true" : "false") + ")", context);
  process.stdout.write(JSON.stringify({status:getNode("status").textContent, cls:getNode("status").className,
    roi:vm.runInContext("payload.roi_idx", context), errors}));
})().catch(e=>{console.error(e);process.exitCode=1;});
"""


def _save(result, *, advance=False, save_mode="checkpoint_v1"):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute the browser editor regression")
    done = subprocess.run(
        [node, "-e", HARNESS, str(SCRIPT)],
        input=json.dumps({"result": result, "advance": advance, "save_mode": save_mode}),
        capture_output=True, text=True, timeout=20,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    out = json.loads(done.stdout)
    assert out["errors"] == []
    return out


SAVED = {"roi_idx": 0, "saved": True, "applied": False}
NOTICE = {"reason": "fewer_than_two_placed_points", "message": MESSAGE}


@pytest.mark.parametrize("advance", [False, True])
def test_a_not_usable_save_shows_the_servers_sentence_with_the_saved_row(advance):
    out = _save({**SAVED, "not_usable_notice": NOTICE}, advance=advance)
    # After Save + Next the next row is on screen and the status still names the saved one.
    assert out["roi"] == (1 if advance else 0)
    assert out["status"].startswith("Checkpoint saved for ROI 0.")
    assert out["status"].endswith(" " + MESSAGE)
    assert out["cls"] == "status error"


def test_a_direct_save_shows_the_notice_too():
    out = _save({"roi_idx": 0, "not_usable_notice": NOTICE}, save_mode="immutable_delta_direct_v1")
    assert out["status"].startswith("Saved ROI 0 directly to the immutable delta.")
    assert out["status"].endswith(" " + MESSAGE) and out["cls"] == "status error"


@pytest.mark.parametrize("result", [
    SAVED,
    {**SAVED, "not_usable_notice": None},
    {**SAVED, "not_usable_notice": {"reason": "fewer_than_two_placed_points"}},
    {**SAVED, "not_usable_notice": {"message": "  "}},
    {**SAVED, "not_usable_notice": {"message": 7}},
])
def test_a_save_without_a_notice_reads_as_before(result):
    out = _save(result)
    assert out["status"] == (
        "Checkpoint saved for ROI 0. 1 checkpoint pending Apply; canonical keypoints were not changed."
    )
    assert out["cls"] == "status"


def test_another_reason_with_its_own_sentence_is_shown_without_an_editor_change():
    other = {"reason": "placed_points_span_too_small", "message": "This row was saved as not usable: too small."}
    out = _save({**SAVED, "not_usable_notice": other})
    assert out["status"].endswith(" This row was saved as not usable: too small.")
