"""Execute the shipped keypoint editor JS: an Apply that reopened the version's review says so."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "src/fisheye/labeling/static/js/keypoint_editor.js"

HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const nodes = new Map(), errors = [];
function getNode(id) {
  if (!nodes.has(id)) nodes.set(id, {width:640, height:640, innerHTML:"", textContent:"", className:"", value:"",
    events:{}, getContext: () => new Proxy({}, {get: () => () => {}}),
    addEventListener(type, handler) {this.events[type] = handler;}});
  return nodes.get(id);
}
const state = (review) => ({position:0,total:1,refined_run:"seed",save_mode:"checkpoint_v1",target_token:"t0",
  checkpoint_save_supported:true, unapplied_session_edit_count:review === "approved" ? 1 : 0,
  apply_available:review === "approved", checkpoint_snapshot_sha256:"d".repeat(64),
  review_status:{state:review}});
const row = {ok:true, roi_idx:0, frame_idx:15, labels:["snout","eye"], frame_index_domain:"acquisition",
  points:[[30,40],[50,60]], not_visible_supported:false, not_visible:[],
  roi_image:{shape:[128,128], pixels:Buffer.alloc(128*128).toString("base64")}, state:state("approved")};
const context = vm.createContext({console, Number, Math, JSON, Uint8Array, Set, Date, crypto:{randomUUID:()=>"apply-1"},
  window:{PALETTE_KEYPOINT_SESSION_ID:"test", addEventListener() {}, crypto:{randomUUID:()=>"apply-1"}},
  document:{getElementById:getNode},
  ImageData:class {constructor(w,h) {this.width=w;this.height=h;this.data=new Uint8Array(w*h*4);}},
  atob:v=>Buffer.from(v,"base64").toString("binary"),
  clearOperatorSupport() {}, showOperatorSupport:e=>errors.push(String(e && e.message || e)),
  readApiPayload:async r=>r.body, mutationStatusSuffix:()=>"",
  createImageCanvasViewport:()=>({imageWidth:128,imageHeight:128,view:{scale:1},
    hasImage:()=>false, setImageData() {}, fit() {}, constrain() {},
    beginPan:()=>false, panMove:()=>false, endPan() {},
    canvasPoint:e=>[e.x,e.y],canvasToImage:(x,y)=>[x,y]}),
  fetch:async (url, options={})=>{
    if (!url.endsWith("/apply")) return {ok:true, body:row};
    const sent = JSON.parse(options.body);
    return {ok:true, body:{ok:true, state:state(input.result.review_reopened ? "needs_review" : "approved"),
      result:{apply_id:sent.apply_id, checkpoint_snapshot_sha256:sent.checkpoint_snapshot_sha256,
        applied_checkpoint_count:1, rows:[0], ...input.result}}};}});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"), context);
(async()=>{
  await new Promise(resolve=>setImmediate(resolve));
  if (input.editFirst) vm.runInContext("points[0] = [31, 41]; localGeneration += 1;", context);
  await vm.runInContext("applyCheckpoints()", context);
  await new Promise(resolve=>setImmediate(resolve));
  process.stdout.write(JSON.stringify({status:getNode("status").textContent, cls:getNode("status").className,
    current:getNode("review-current").textContent, review:vm.runInContext("currentReviewState()", context), errors}));
})().catch(e=>{console.error(e);process.exitCode=1;});
"""

REOPENED = {"state": "needs_review", "method": "reopened_by_keypoint_edit", "changed_row_count": 2}
APPLIED = "Applied 1 saved checkpoint to canonical keypoints. 0 pending Apply."
NOTE = (" This keypoint version was approved; 2 edited rows set its review back to needs_review."
        " Approve it again when the edits are done.")


def _apply(result, edit_first=False):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute the browser editor regression")
    done = subprocess.run(
        [node, "-e", HARNESS, str(SCRIPT)], input=json.dumps({"result": result, "editFirst": edit_first}),
        capture_output=True, text=True, timeout=20,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    out = json.loads(done.stdout)
    assert out["errors"] == [], out
    return out


@pytest.mark.parametrize("edit_first", [False, True])
def test_an_apply_that_reopened_the_review_says_so_and_shows_the_stored_state(edit_first):
    """Also when the row on screen was edited since the Apply started and is not replaced."""
    out = _apply({"review_reopened": REOPENED}, edit_first=edit_first)
    assert out["status"].endswith(NOTE) and out["cls"] == "status error"
    assert out["review"] == "needs_review" and out["current"] == "Current: needs_review"


@pytest.mark.parametrize("result", [{}, {"review_reopened": None}, {"review_reopened": {"state": "approved"}}])
def test_any_other_apply_reads_as_before(result):
    out = _apply(result)
    assert NOTE.strip() not in out["status"] and out["cls"] == "status"
    assert out["review"] == "approved"
