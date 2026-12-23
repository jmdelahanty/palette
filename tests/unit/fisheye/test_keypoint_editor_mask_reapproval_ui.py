"""Execute the shipped keypoint editor JS for outdated mask-derived labels.

The editor draws the corrected mask outline through the same image-to-canvas
mapping as the points, shows the outdated notice, posts re-approval to its own
route, and says after an ordinary approval that export still refuses.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

HARNESS = r"""
const fs = require("fs"), vm = require("vm"), assert = require("assert");
const mode = process.argv[2];
const nodes = new Map(), requests = [], calls = [];
const recorder = new Proxy({}, {get: (target, name) => {
  if (name in target) return target[name];
  return (...args) => { calls.push([String(name), ...args]); };
}, set: (target, name, value) => { target[name] = value; return true; }});
function getNode(id) {
  if (!nodes.has(id)) nodes.set(id, {id, width:640, height:640, innerHTML:"", textContent:"",
    className:"", hidden:false, disabled:false, value:"approved", events:{},
    getContext: () => recorder,
    addEventListener(type, handler) {this.events[type] = handler;}});
  return nodes.get(id);
}
const notice = {status:"outdated", message:"These labels were derived from masks that have since been corrected.",
  outdated_rows:[{roi_idx:0}, {roi_idx:2}], reapproval_available:true, review_state:"approved",
  rows_to_view:[0, 2], rows_changed_since_viewed:[],
  ordinary_approve_warning: mode === "outdated" ? "Setting the review state in this task records it for this task's 2 row(s) only." : null};
const recordNotice = {status:"current", message:"These labels are current with their masks.", outdated_rows:[],
  reapproval_available:false, review_state:"approved", reapproval_record_row_count:2,
  ordinary_approve_warning:"Setting any review state here, approved included, rewrites the version's review status and discards that re-approval."};
const state = (extra={}) => ({position:0, total:3, refined_run:"pose_edit", target_token:"tok-1",
  review_status:{state:"pending"}, ...extra});
const roi = {ok:true, roi_idx:0, frame_idx:35, labels:["a","b"], frame_index_domain:"acquisition",
  points:[[3.5,4.5],[null,null]], not_visible_supported:false, not_visible:[],
  roi_image:{shape:[8,8], pixels:Buffer.alloc(64).toString("base64")},
  state: state(mode === "current" ? {} : mode === "record" ? {mask_derivation: recordNotice} : {mask_derivation: notice})};
if (mode === "outdated") {
  roi.mask_reapproval_row = {roi_idx:0, outdated:true, channels:["eye_left"], point_convention:"continuous",
    served:true, empty_channels:["swim_bladder"],
    outlines:[{run:"refined_subject_masks_runs/m", channel:"eye_left", changed:true,
      points:[[2.5,1.5],[3.5,1.5],[4.5,1.5],[4.5,2.5],[3.5,2.5],[2.5,2.5]]},
      {run:"refined_subject_masks_runs/m", channel:"subject_body", changed:false, points:[[3.5,4.5]]},
      {run:"refined_subject_masks_runs/m", channel:"swim_bladder", changed:false, empty:true, points:[]}]};
}
let reapprovalResponse = {ok:true, result:{reapproved_rows:[{roi_idx:0},{roi_idx:2}]}, state:state()};
const context = vm.createContext({console, Number, Math, JSON, Uint8Array, Set, Array, String, Boolean,
  window:{PALETTE_KEYPOINT_SESSION_ID:"s1", addEventListener() {}},
  document:{getElementById:getNode},
  ImageData:class {constructor(w,h) {this.width=w;this.height=h;this.data=new Uint8Array(w*h*4);}},
  atob:v=>Buffer.from(v,"base64").toString("binary"),
  clearOperatorSupport() {}, showOperatorSupport() {}, scopedReviewMessage:()=>"",
  readApiPayload:async r=>r.body, mutationStatusSuffix:()=>"",
  apiFailure:(response, data)=>new Error(String(data.error || "failed")),
  createImageCanvasViewport:()=>({imageWidth:8,imageHeight:8,view:{scale:1},
    hasImage:()=>true, drawImage() {}, setImageData() {}, fit() {}, constrain() {},
    beginPan:()=>false, panMove:()=>false, endPan() {},
    canvasPoint:e=>[e.x,e.y], canvasToImage:(x,y)=>[x/2,y/2], imageToCanvas:(x,y)=>[x*2,y*2]}),
  fetch:async (url, options={})=>{
    requests.push({url, ...options});
    if (url.endsWith("/mask-reapproval")) {
      const body = reapprovalResponse;
      return {ok: body.ok, status: body.ok ? 200 : 409, body};
    }
    if (url.endsWith("/review-status")) {
      return {ok:true, body:{ok:true, result:{review_status:{state:"approved"}}, state:state({mask_derivation: notice})}};
    }
    return {ok:true, body:roi};
  }});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"), context);
const run = (code) => vm.runInContext(code, context);
(async()=>{
  await new Promise(resolve=>setImmediate(resolve));
  if (mode === "cap") {
    const list = (n) => JSON.stringify([...Array(n).keys()]);
    const twenty = [...Array(20).keys()].join(", ");
    assert.strictEqual(run("cappedRowList(" + list(20) + ")"), twenty);
    assert.strictEqual(run("cappedRowList(" + list(21) + ")"), twenty + " and 1 more");
    assert.strictEqual(run("cappedRowList(" + list(300) + ")"), twenty + " and 280 more");
    // The notice uses it for the rows still to view.
    run("payload.state.mask_derivation = {...payload.state.mask_derivation, rows_to_view: " + list(300) + "}");
    run("renderMaskReapproval(payload.state)");
    const text = getNode("mask-reapproval-notice").textContent;
    assert(text.includes("Rows still to view (ROI): " + twenty + " and 280 more."), text);
    return;
  }
  const controls = getNode("mask-reapproval-controls");
  const approveWarning = getNode("ordinary-approve-warning");
  if (mode === "current") {
    assert.strictEqual(controls.hidden, true);
    assert.strictEqual(approveWarning.hidden, true);
    assert(!calls.some(c => c[0] === "lineTo"), "no outline for a current version");
    return;
  }
  if (mode === "record") {
    // Shown next to the ordinary review control before anything is pressed.
    assert.strictEqual(approveWarning.hidden, false);
    assert(approveWarning.textContent.includes("discards that re-approval"));
    assert.strictEqual(getNode("mask-reapproval-button").hidden, true);
    assert(requests.every(r => !r.method), "nothing was posted");
    assert(getNode("mask-reapproval-notice").textContent.includes("current with their masks"));
    return;
  }
  assert.strictEqual(approveWarning.hidden, false);
  assert(approveWarning.textContent.includes("this task's 2 row(s) only"));
  // The outline goes through imageToCanvas exactly like the points: the
  // continuous point (2.5, 1.5) lands on canvas (5, 3).
  run("draw()");
  const moves = calls.filter(c => c[0] === "moveTo");
  assert.deepStrictEqual(moves[0].slice(1), [5, 3]);
  const lines = calls.filter(c => c[0] === "lineTo").slice(0, 5).map(c => c.slice(1));
  assert.deepStrictEqual(lines, [[7,3],[9,3],[9,5],[7,5],[5,5]]);
  const singles = calls.filter(c => c[0] === "arc" && c[1] === 7 && c[2] === 9);
  assert(singles.length >= 2, "a one-pixel outline is a dot at the same place as the point (3.5, 4.5)");
  assert.strictEqual(controls.hidden, false);
  const text = getNode("mask-reapproval-notice").textContent;
  assert(text.includes("since been corrected"));
  // Row 0 is on screen and recorded as shown, so only row 2 is still to view.
  assert(text.includes("Rows still to view (ROI): 2."), text);
  assert(text.includes("This row is outdated (eye_left)"));
  assert(text.includes("corrected mask empty (erased) for swim_bladder"));
  assert(text.includes("records that you were shown these masks"));
  assert.strictEqual(getNode("mask-reapproval-button").hidden, false);
  assert.strictEqual(getNode("mask-reapproval-button").disabled, false);

  // Refused: the rows still to view are named.
  reapprovalResponse = {ok:false, error:"mask_reapproval_rows_not_viewed", rows_not_viewed:[{roi_idx:2}],
    rows_changed_since_viewed:[]};
  await run("reapproveAgainstMasks()");
  const posted = requests.filter(r => r.url.endsWith("/keypoints/mask-reapproval"));
  assert.strictEqual(posted.length, 1);
  assert.deepStrictEqual(JSON.parse(posted[0].body), {target_token:"tok-1"});
  assert.strictEqual(getNode("status").className, "status error");
  assert(getNode("status").textContent.includes("ROI 2"));
  // Accepted.
  reapprovalResponse = {ok:true, result:{reapproved_rows:[{roi_idx:0},{roi_idx:2}]}, state:state()};
  await run("reapproveAgainstMasks()");
  assert(getNode("status").textContent.startsWith("Re-approved 2 row(s)"));

  // An ordinary approval of an outdated version says export still refuses.
  getNode("review-state").value = "approved";
  run("reviewSelectChanged()");  // what the select's onchange does
  await run("setReviewStatus()");
  assert.strictEqual(getNode("status").className, "status error");
  assert(getNode("status").textContent.includes("since been corrected"));
  const reviewPost = requests.find(r => r.url.endsWith("/review-status"));
  assert.strictEqual(JSON.parse(reviewPost.body).state, "approved");
})().catch(e=>{console.error(e);process.exitCode=1;});
"""


@pytest.mark.parametrize("mode", ["outdated", "current", "record", "cap"])
def test_editor_outline_notice_and_reapproval(mode):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute the browser editor regression")
    script = (
        Path(__file__).resolve().parents[3]
        / "src/fisheye/labeling/static/js/keypoint_editor.js"
    )
    result = subprocess.run(
        [node, "-e", HARNESS, str(script), mode],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
