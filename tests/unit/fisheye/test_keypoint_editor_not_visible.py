"""Execute the shipped editor JS: V marks a point not visible and lets the row save."""

import shutil
import subprocess
from pathlib import Path

import pytest

HARNESS = r"""
const fs = require("fs"), vm = require("vm"), assert = require("assert");
const supported = process.argv[2] === "supported";
const nodes = new Map(), requests = [], errors = [], statuses = [];
const pointPayload = [[30,40],[50,60],[null,null],[null,null]];
function getNode(id) {
  if (!nodes.has(id)) nodes.set(id, {width:640, height:640, innerHTML:"", events:{},
    getContext: () => new Proxy({}, {get: () => () => {}}),
    addEventListener(type, handler) {this.events[type] = handler;}});
  return nodes.get(id);
}
const response = {ok:true, roi_idx:0, frame_idx:15, labels:["snout","eye","fin_l","fin_r"],
  frame_index_domain:"acquisition", points:pointPayload,
  not_visible_supported:supported, not_visible:[],
  roi_image:{shape:[128,128], pixels:Buffer.alloc(128*128).toString("base64")},
  state:{position:0,total:1,refined_run:"seed"}};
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
  fetch:async (url, options={})=>{requests.push({url,...options});return {ok:true,body:
    url.endsWith("/save")?{ok:true,result:{roi_idx:0}}:response};}});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"), context);
const run = (code) => vm.runInContext(code, context);
(async()=>{
  await new Promise(resolve=>setImmediate(resolve));
  assert.strictEqual(getNode("not-visible-button").hidden, !supported);
  assert.strictEqual(run("activePoint"), 2);
  run("toggleNotVisible()");
  if (!supported) {
    assert.strictEqual(getNode("status").className, "status error");
    assert.strictEqual(run("notVisible.size"), 0);
    await run("save(false)");
    assert(errors.pop().includes("missing landmark"));
    assert(!requests.some(r=>r.url.endsWith("/save")));
    return;
  }
  // Marking moves on to the next point that still needs placing.
  assert.strictEqual(run("activePoint"), 3);
  assert(getNode("points").innerHTML.includes("not visible"));
  assert.strictEqual(run("hasUnsavedEdits()"), true);
  await run("save(false)");
  assert(errors.pop().includes("missing landmark"));
  // Placing the fourth point by click leaves only the marked point unplaced.
  getNode("canvas").events.mousedown({x:90,y:70,preventDefault(){}});
  await run("save(false)");
  assert.strictEqual(errors.length, 0);
  const body = JSON.parse(requests.find(r=>r.url.endsWith("/save")).body);
  assert.deepStrictEqual(body.not_visible, [2]);
  assert.deepStrictEqual(body.points, [[30,40],[50,60],[null,null],[90,70]]);
  // A click with the marked point active places it and clears the mark.
  run("setActivePoint(2)");
  getNode("canvas").events.mousedown({x:10,y:12,preventDefault(){}});
  assert.strictEqual(run("notVisible.has(2)"), false);
  // V on a marked point unmarks it.
  run("toggleNotVisible()");
  run("setActivePoint(2)");
  run("toggleNotVisible()");
  assert.strictEqual(run("notVisible.has(2)"), false);
})().catch(e=>{console.error(e);process.exitCode=1;});
"""


@pytest.mark.parametrize("mode", ["supported", "unsupported"])
def test_browser_marks_a_point_not_visible_only_where_the_run_allows(mode):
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
