// The mask editor shows a refused tail refresh (mask-sourced head points) as
// a notice, only for the current mask revision. Run by
// test_native_mask_tail_head_source.py through Node.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const script = fs.readFileSync("src/fisheye/labeling/static/js/subject_mask_editor.js", "utf8");
const DETAIL = "Tail successor refresh does not support ... --head-source masks <b>x</b>";

async function summaryFor(tailRefresh, editRevision) {
  const nodes = new Map();
  const node = (id) => {
    if (!nodes.has(id)) nodes.set(id, {
      id, style: {}, dataset: {}, innerHTML: "", textContent: "", value: "",
      hidden: false, disabled: false, addEventListener() {},
      getContext() { return {putImageData() {}}; },
    });
    return nodes.get(id);
  };
  const raw = (values, shape) => ({pixels: Buffer.from(values).toString("base64"), shape});
  const initial = {
    ok: true, roi_idx: 0, frame_idx: 15, component_name: "eye_left",
    refined_run: "mask_tail_edit_m1", mask_area_px: 2,
    roi_image: raw([0, 0, 0, 0], [2, 2]), mask: raw([0, 0, 1, 1], [2, 2]),
    state: {
      position: 0, total: 1, edit_revision: editRevision, target_token: "row-token",
      qc_status: "complete", tail_refresh: tailRefresh,
    },
  };
  const context = {
    console, Uint8Array, Uint8ClampedArray, Buffer, setTimeout,
    atob: (value) => Buffer.from(value, "base64").toString("binary"),
    btoa: (value) => Buffer.from(value, "binary").toString("base64"),
    ImageData: class { constructor(width, height) { this.width = width; this.height = height; this.data = new Uint8ClampedArray(width * height * 4); } },
    document: {
      getElementById: node,
      createElement: () => ({width: 0, height: 0, getContext() { return {putImageData() {}}; }}),
      querySelectorAll: () => [],
    },
    window: {
      PALETTE_SUBJECT_MASK_SESSION_ID: "session-one",
      addEventListener() {},
      requestAnimationFrame() {},
      crypto: {randomUUID: () => "apply-one"},
    },
    createImageCanvasViewport: () => ({
      imageWidth: 2, imageHeight: 2, view: {scale: 1},
      setImageData() {}, hasImage: () => false, handleWheel() {}, endPan() {},
    }),
    readApiPayload: async (response) => response.body,
    apiFailure: () => new Error("API failed"),
    // The page's real helper escapes HTML; mark escaping visibly here.
    escapeSupportText: (text) => "[" + String(text).replaceAll("<", "&lt;").replaceAll(">", "&gt;") + "]",
    mutationStatusSuffix: () => "",
    showOperatorSupport: (error) => { throw error; },
    clearOperatorSupport() {},
    fetch: async (url) => {
      if (url.endsWith("/roi/current")) return {ok: true, body: initial};
      if (url.endsWith("/roi/status")) return {ok: true, body: {ok: true, roi_idx: 0}};
      throw new Error("Unexpected URL: " + url);
    },
  };
  vm.createContext(context);
  vm.runInContext(script, context, {filename: "subject_mask_editor.js"});
  await new Promise(setImmediate);
  return node("summary").innerHTML;
}

(async () => {
  const refusal = {
    tail_refresh_status: "not_supported_mask_head_source",
    tail_refresh_detail: DETAIL,
    tail_refresh_mask_revision: 3,
  };
  const shown = await summaryFor(refusal, 3);
  assert.match(shown, /class="status error"><b>Tail review not refreshed<\/b> Mask revision 3\. \[/);
  assert(shown.includes("--head-source masks &lt;b&gt;x&lt;/b&gt;]"), "detail must be escaped");
  assert(!shown.includes("Refreshed tail review"));
  const older = await summaryFor(refusal, 4);
  assert(!older.includes("Tail review not refreshed"), "an older revision's refusal must not show");
  assert(!shown.includes("re-approve them in"), "no task, no re-approval line");
  const withTask = await summaryFor({...refusal, tail_refresh_tasks: [
    {task_id: "native-mask-reapproval-pose-r3", workflow_kind: "keypoints", title: "Re-approve"},
  ]}, 3);
  assert(withTask.includes("re-approve them in [native-mask-reapproval-pose-r3]"));
  const unapproved = await summaryFor({...refusal, tail_refresh_outdated_unapproved: [
    {refined_run: "pose_m1", review_state: "pending", outdated_row_count: 2},
  ]}, 3);
  assert(unapproved.includes("1 version(s) not approved yet ([pose_m1]) are outdated against the corrected masks. Keep labeling: finish and approve each version, then re-approve its outdated rows against the corrected masks in the keypoint editor, which lists them and draws the corrected outlines. Regenerating instead starts fresh: hand-placed points and hand corrections are lost."));
  assert(!unapproved.includes("cannot be re-approved") && !unapproved.includes("must be regenerated"));
  assert(!unapproved.includes("re-approve them in"));
  const failed = await summaryFor({...refusal, tail_refresh_reapproval_task_error: "ValueError: no <b>"}, 3);
  assert(failed.includes("the re-approval task could not be created ([ValueError: no &lt;b&gt;]). Tell the administrator."));
  assert(!shown.includes("could not be created"));
  const none = await summaryFor({}, 3);
  assert(!none.includes("Tail review not refreshed"));
  const complete = await summaryFor({
    tail_refresh_status: "complete", tail_refresh_mask_revision: 3, tail_refresh_tasks: [],
    tail_refresh_failures: [], tail_refresh_valid_rows: 1, tail_refresh_training_eligible_rows: 1,
    tail_refresh_manual_point_count: 0,
  }, 3);
  assert(complete.includes("Refreshed tail review") && !complete.includes("Tail review not refreshed"));
})().catch((error) => { console.error(error); process.exitCode = 1; });
