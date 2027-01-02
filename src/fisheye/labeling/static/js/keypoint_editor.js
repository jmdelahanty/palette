    const sessionId = window.PALETTE_KEYPOINT_SESSION_ID || "";
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    let payload = null;
    let points = [];
    let activePoint = -1;
    let dragging = false;
    let showText = true;
    let foregroundBusy = false;
    let applyBusy = false;
    let localGeneration = 0;
    let checkpointStateGeneration = 0;
    let foregroundOperationGeneration = 0;
    let uncertainApplyAttempt = null;
    let savedPointsJson = "[]";
    let reviewSelectTouched = false;
    // Point indices a person marked not visible; each is saved as NaN.
    let notVisible = new Set();

    function notVisibleList() {
      return [...notVisible].sort((a, b) => a - b);
    }

    function editStateJson() {
      return JSON.stringify([points, notVisibleList()]);
    }

    function needsPlacing(index) {
      return !notVisible.has(index) && points[index].some((value) => !Number.isFinite(value));
    }

    function hasUnsavedEdits() {
      return Boolean(payload) && editStateJson() !== savedPointsJson;
    }

    // Leaving a row (Prev/Next/closing the tab) must never drop unsaved
    // points silently.
    function confirmDiscardUnsaved(action) {
      if (!hasUnsavedEdits()) return true;
      const roi = payload?.roi_idx ?? "this row";
      return window.confirm(
        "ROI " + roi + " has unsaved keypoint changes. Discard them and " + action + "?\n\n" +
        "Cancel keeps you here; press S to save."
      );
    }

    function currentReviewState() {
      // A task covering only some rows shows its own state, not the run's.
      const scoped = payload?.state?.task_review_scope;
      return String((scoped ? scoped.state : payload?.state?.review_status?.state) || "pending");
    }

    // The control shows the saved state; it never preselects a value to apply.
    function syncReviewControl() {
      const select = document.getElementById("review-state");
      const current = currentReviewState();
      if (select && !reviewSelectTouched) select.value = current;
      const label = document.getElementById("review-current");
      if (label) label.textContent = "Current: " + current;
    }

    function reviewSelectChanged() {
      reviewSelectTouched = true;
      refreshControls();
    }
    const foregroundControlIds = [
      "nav-prev-button",
      "nav-next-button",
      "save-button",
      "save-next-button",
      "no-keypoints-button",
      "detection-issue-button",
      "not-visible-button"
    ];
    const checkpointStateFields = [
      "checkpoint_save_supported",
      "save_mode",
      "unapplied_session_edit_count",
      "active_session_edit_count",
      "applying_session_edit_count",
      "pending_apply_effect_count",
      "selected_session_edit_count",
      "checkpoint_snapshot_sha256",
      "apply_available",
      "resumable_apply_id",
      "resumable_checkpoint_snapshot_sha256"
    ];
    const keypointPalette = [
      "#e4572e",
      "#1479ff",
      "#00a86b",
      "#f0b429",
      "#b83280",
      "#7c3aed",
      "#00a6a6",
      "#d97706",
      "#ef4444",
      "#4b5563",
      "#84cc16",
      "#06b6d4"
    ];

    function keypointColor(index) {
      return keypointPalette[Math.abs(Number(index) || 0) % keypointPalette.length];
    }

    // Category colours from keypoint_style.js when the page loads it; the
    // index palette otherwise.
    let pointStyleCache = {labels: null, styles: []};
    function pointStyles() {
      const labels = (payload && payload.labels) || [];
      if (pointStyleCache.labels !== labels) {
        pointStyleCache = {
          labels,
          styles: typeof keypointStyles === "function" ? keypointStyles(labels) : [],
        };
      }
      return pointStyleCache.styles;
    }

    function pointStyle(index) {
      return pointStyles()[index]
        || {color: keypointColor(index), hollow: false, category: "other", categoryName: "Landmarks"};
    }

    function pointHotkey(index) {
      if (index < 9) return String(index + 1);
      return index === 9 ? "0" : "";
    }

    function decodeKeypoints(values) {
      // JSON null is a missing landmark; Number(null) would invent (0, 0).
      return values.map((point) => point.map((v) =>
        typeof v === "number" && Number.isFinite(v) ? v : NaN));
    }

    function setStatus(text, isError=false) {
      const node = document.getElementById("status");
      node.textContent = text;
      node.className = isError ? "status error" : "status";
      if (!isError) clearOperatorSupport();
    }

    function stateCount(state, name) {
      const value = Number(state?.[name]);
      return Number.isFinite(value) && value > 0 ? Math.floor(value) : 0;
    }

    function supportsCheckpointSave(state=payload?.state) {
      return state?.checkpoint_save_supported === true;
    }

    function isDirectDeltaSave(state=payload?.state) {
      return state?.save_mode === "immutable_delta_direct_v1";
    }

    function hasPendingCheckpointWork(state=payload?.state) {
      if (!supportsCheckpointSave(state) || isDirectDeltaSave(state)) return false;
      return stateCount(state, "unapplied_session_edit_count") > 0
        || stateCount(state, "active_session_edit_count") > 0
        || stateCount(state, "applying_session_edit_count") > 0
        || Boolean(state?.checkpoint_snapshot_sha256)
        || state?.apply_available === true
        || Boolean(state?.resumable_apply_id)
        || Boolean(uncertainApplyAttempt);
    }

    function recoveredApplyAttempt(state=payload?.state) {
      const applyId = state?.resumable_apply_id;
      const snapshotDigest = state?.resumable_checkpoint_snapshot_sha256;
      return applyId && snapshotDigest
        ? {applyId: String(applyId), snapshotDigest: String(snapshotDigest)}
        : null;
    }

    function canStartApply(state=payload?.state) {
      if (!supportsCheckpointSave(state) || state?.save_mode !== "checkpoint_v1") return false;
      if (uncertainApplyAttempt || recoveredApplyAttempt(state)) return true;
      return state?.apply_available === true && Boolean(state?.checkpoint_snapshot_sha256);
    }

    function refreshControls() {
      foregroundControlIds.forEach((id) => {
        const node = document.getElementById(id);
        if (node) node.disabled = foregroundBusy;
      });
      const pendingGuard = hasPendingCheckpointWork();
      const reviewButton = document.getElementById("set-review-button");
      const reviewSelect = document.getElementById("review-state");
      const completeButton = document.getElementById("complete-task-button");
      syncReviewControl();
      if (reviewButton) {
        reviewButton.disabled = foregroundBusy || pendingGuard
          || (reviewSelect && reviewSelect.value === currentReviewState());
      }
      if (reviewSelect) reviewSelect.disabled = foregroundBusy || pendingGuard;
      if (completeButton) completeButton.disabled = foregroundBusy || pendingGuard;
      const reapprovalButton = document.getElementById("mask-reapproval-button");
      if (reapprovalButton) {
        reapprovalButton.disabled = foregroundBusy || pendingGuard
          || payload?.state?.mask_derivation?.reapproval_available !== true;
      }
      const applyButton = document.getElementById("apply-button");
      if (applyButton) applyButton.disabled = foregroundBusy || applyBusy || !canStartApply();
      const notVisibleButton = document.getElementById("not-visible-button");
      if (notVisibleButton) notVisibleButton.hidden = payload?.not_visible_supported !== true;
    }

    function beginForeground() {
      if (foregroundBusy) return false;
      foregroundBusy = true;
      foregroundOperationGeneration += 1;
      localGeneration += 1;
      dragging = false;
      refreshControls();
      return true;
    }

    function endForeground() {
      foregroundBusy = false;
      refreshControls();
    }

    function checkpointGuardMessage() {
      return "Apply all saved keypoint checkpoints before changing review status or completing this task.";
    }

    const viewport = createImageCanvasViewport(canvas, draw);
    if (typeof attachImageDisplayControls === "function") attachImageDisplayControls(viewport);

    function decodeRawImage(image) {
      const raw = atob(image.pixels);
      const bytes = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
      const h = image.shape[0];
      const w = image.shape[1];
      const c = image.shape.length >= 3 ? image.shape[2] : 1;
      const out = new ImageData(w, h);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const src = (y * w + x) * c;
          const dst = (y * w + x) * 4;
          if (c === 1) {
            const v = bytes[y * w + x];
            out.data[dst] = v;
            out.data[dst + 1] = v;
            out.data[dst + 2] = v;
          } else {
            out.data[dst] = bytes[src];
            out.data[dst + 1] = bytes[src + 1] ?? bytes[src];
            out.data[dst + 2] = bytes[src + 2] ?? bytes[src];
          }
          out.data[dst + 3] = 255;
        }
      }
      return out;
    }

    function fitView(redraw=true) {
      viewport.fit(redraw);
    }

    function constrainView() {
      viewport.constrain();
    }

    function prepareImageSurface() {
      const image = decodeRawImage(payload.roi_image);
      const sizeChanged = viewport.imageWidth !== image.width || viewport.imageHeight !== image.height;
      viewport.setImageData(image, {resetView: sizeChanged});
    }

    // Points and labels go on a transparent overlay at screen resolution when
    // the page provides one, so they stay sharp over the pixelated crop; the
    // crop canvas itself is used otherwise.
    const overlay = document.getElementById("keypoint-overlay");
    const overlayCtx = overlay && typeof overlay.getContext === "function" ? overlay.getContext("2d") : null;

    function markerLayer() {
      if (overlayCtx && typeof canvas.getBoundingClientRect === "function") {
        const rect = canvas.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        const width = Math.max(1, Math.round(rect.width * dpr));
        const height = Math.max(1, Math.round(rect.height * dpr));
        if (overlay.width !== width) overlay.width = width;
        if (overlay.height !== height) overlay.height = height;
        overlayCtx.clearRect(0, 0, width, height);
        if (rect.width > 0 && canvas.width > 0) {
          return {
            ctx: overlayCtx,
            sx: width / canvas.width,
            sy: height / canvas.height,
            radius: 5 * dpr,
            font: 12 * dpr,
            thin: 1.5 * dpr,
            ring: 2.5 * dpr,
          };
        }
      }
      return {
        ctx,
        sx: 1,
        sy: 1,
        radius: Math.max(2, Math.min(5, canvas.width / 120)),
        font: Math.max(8, Math.min(12, canvas.width / 38)),
        thin: Math.max(1, Math.min(2, canvas.width / 320)),
        ring: Math.max(2, Math.min(3, canvas.width / 160)),
      };
    }

    // The corrected mask outline of an outdated mask-derived row. Its points
    // are continuous ROI coordinates (pixel i is centred at i + 0.5), the
    // same convention as the keypoints, so both go through imageToCanvas.
    function drawMaskOutlines(layer) {
      const row = payload?.mask_reapproval_row;
      const outlines = Array.isArray(row?.outlines) ? row.outlines : [];
      const g = layer.ctx;
      outlines.forEach((outline) => {
        const outlinePoints = Array.isArray(outline?.points) ? outline.points : [];
        if (!outlinePoints.length) return;
        const canvasPoints = outlinePoints.map((point) => {
          const [canvasX, canvasY] = imageToCanvas(Number(point[0]), Number(point[1]));
          return [canvasX * layer.sx, canvasY * layer.sy];
        });
        g.beginPath();
        if (canvasPoints.length === 1) {
          g.arc(canvasPoints[0][0], canvasPoints[0][1], layer.thin * 2, 0, Math.PI * 2);
        } else {
          canvasPoints.forEach(([px, py], index) => {
            if (index === 0) g.moveTo(px, py);
            else g.lineTo(px, py);
          });
          g.closePath();
        }
        g.lineWidth = layer.thin;
        g.strokeStyle = outline.changed ? "#ff2bd6" : "#00e5ff";
        g.stroke();
      });
    }

    function draw() {
      if (!payload || !viewport.hasImage()) return;
      viewport.drawImage();
      const layer = markerLayer();
      const g = layer.ctx;
      drawMaskOutlines(layer);
      const labelOffset = layer.radius + layer.ring + 2;
      g.font = `${layer.font}px "IBM Plex Sans", system-ui, sans-serif`;
      g.textBaseline = "alphabetic";
      points.forEach((point, index) => {
        const x = Number(point[0]);
        const y = Number(point[1]);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return;
        const [canvasX, canvasY] = imageToCanvas(x, y);
        const px = canvasX * layer.sx;
        const py = canvasY * layer.sy;
        const style = pointStyle(index);
        g.beginPath();
        g.arc(px, py, layer.radius, 0, Math.PI * 2);
        // Left (or unpaired) points are solid; the right of a pair is a ring.
        g.fillStyle = style.hollow ? "#0f1411" : style.color;
        g.fill();
        g.lineWidth = style.hollow ? layer.ring : layer.thin;
        g.strokeStyle = style.hollow ? style.color : "#0f1411";
        g.stroke();
        if (index === activePoint) {
          g.beginPath();
          g.arc(px, py, layer.radius + layer.ring + 1, 0, Math.PI * 2);
          g.lineWidth = layer.thin;
          g.strokeStyle = "white";
          g.stroke();
        }
        if (showText) {
          const text = payload.labels[index] || String(index + 1);
          const tx = px + labelOffset;
          const ty = py - labelOffset;
          // A dark outline keeps white text readable over any pixel.
          if (typeof g.strokeText === "function") {
            g.lineWidth = layer.ring;
            g.strokeStyle = "rgba(15, 20, 17, 0.85)";
            g.lineJoin = "round";
            g.strokeText(text, tx, ty);
          }
          g.fillStyle = "white";
          g.fillText(text, tx, ty);
        }
      });
    }

    function renderPoints() {
      const row = (index) => {
        const point = points[index];
        const x = Number(point[0]);
        const y = Number(point[1]);
        const label = payload.labels[index] || String(index + 1);
        const active = index === activePoint;
        const style = pointStyle(index);
        const key = pointHotkey(index);
        const coordinates = notVisible.has(index)
          ? "not visible"
          : Number.isFinite(x) && Number.isFinite(y) ? `${x.toFixed(1)}, ${y.toFixed(1)}` : "missing";
        return `<div class="point-row${active ? " active" : ""}" role="button" tabindex="0" data-point-index="${index}"${active ? ' aria-current="true"' : ""}>`
          + `<span class="kp-swatch${style.hollow ? " hollow" : ""}" style="--kp:${style.color}"></span>`
          + `<span class="kp-name">${label}</span><span class="kp-coord">${coordinates}</span>`
          + (key ? `<kbd>${key}</kbd>` : "") + `</div>`;
      };
      const styles = points.map((_, index) => pointStyle(index));
      const groups = typeof keypointGroups === "function" && pointStyles().length === points.length
        ? keypointGroups(styles)
        : [{name: "Landmarks", indices: points.map((_, index) => index)}];
      document.getElementById("points").innerHTML = groups.map((group) => {
        const first = styles[group.indices[0]].color;
        const last = styles[group.indices[group.indices.length - 1]].color;
        return `<div class="kp-group"><div class="kp-group-head">`
          + `<span class="kp-ramp" style="background:linear-gradient(90deg, ${first}, ${last})"></span>`
          + `<b>${group.name}</b><span>${group.indices.length}</span></div>`
          + group.indices.map(row).join("") + `</div>`;
      }).join("");
      const placed = points.filter((point) => Number.isFinite(Number(point[0])) && Number.isFinite(Number(point[1]))).length;
      const count = document.getElementById("points-placed");
      if (count) count.textContent = `${placed} of ${points.length} placed`;
      const legend = document.getElementById("keypoint-legend");
      if (legend) legend.innerHTML = groups.map((group) => {
        const first = styles[group.indices[0]].color;
        const last = styles[group.indices[group.indices.length - 1]].color;
        return `<span><span class="kp-ramp" style="background:linear-gradient(90deg, ${first}, ${last})"></span>${group.name}</span>`;
      }).join("") + (styles.some((style) => style.hollow)
        ? `<span><span class="kp-swatch" style="--kp:#e6ece7"></span>left</span><span><span class="kp-swatch hollow" style="--kp:#e6ece7"></span>right</span>`
        : "");
    }

    function renderSummary() {
      const state = payload.state || {};
      const immutableDeltaReview = isDirectDeltaSave(state)
        || (Boolean(state.immutable_base) && state.edit_storage === "delta_generation");
      const recoveredReview = Boolean(state.recovered_roi_only);
      const mutableReviewControls = document.getElementById("mutable-review-controls");
      const immutableReviewNote = document.getElementById("immutable-delta-review-note");
      if (mutableReviewControls) mutableReviewControls.hidden = immutableDeltaReview;
      if (immutableReviewNote) {
        immutableReviewNote.hidden = !immutableDeltaReview && !recoveredReview;
        if (recoveredReview && !immutableDeltaReview) immutableReviewNote.textContent = "Crop-only training labels: rows are checkpointed and written with Apply. Setting the review records it for training only; it never selects the recording's keypoints.";
      }
      const editStorage = immutableDeltaReview
        ? `delta ${state.delta_run || ""}/${state.delta_generation || ""}`
        : "mutable run";
      const checkpointSupported = supportsCheckpointSave(state);
      const directDeltaSave = isDirectDeltaSave(state);
      const knownSaveMode = checkpointSupported || directDeltaSave;
      const unappliedCount = stateCount(state, "unapplied_session_edit_count");
      const activeCount = stateCount(state, "active_session_edit_count");
      const applyingCount = stateCount(state, "applying_session_edit_count");
      const pendingApplyEffectCount = stateCount(state, "pending_apply_effect_count");
      const finishApply = pendingApplyEffectCount > 0
        && Boolean(state.resumable_apply_id)
        && Boolean(state.resumable_checkpoint_snapshot_sha256);
      const checkpointStatus = document.getElementById("checkpoint-status");
      if (checkpointStatus) {
        checkpointStatus.hidden = !knownSaveMode;
        checkpointStatus.textContent = directDeltaSave
          ? "Save mode: direct immutable delta; each Save is applied immediately to the task delta."
          : finishApply
            ? "Labels are applied; finish recording this Apply."
            : `${unappliedCount} saved checkpoint${unappliedCount === 1 ? "" : "s"} pending Apply (${activeCount} ready, ${applyingCount} applying).`;
      }
      const applyControls = document.getElementById("apply-controls");
      if (applyControls) {
        applyControls.hidden = !checkpointSupported || state.save_mode !== "checkpoint_v1";
      }
      const directSaveNote = document.getElementById("immutable-direct-save-note");
      if (directSaveNote) directSaveNote.hidden = !directDeltaSave;
      const applyButton = document.getElementById("apply-button");
      if (applyButton) applyButton.textContent = finishApply
        ? "Finish Apply"
        : "Apply saved rows";
      const applyHelp = document.getElementById("apply-help");
      if (applyHelp) applyHelp.textContent = finishApply
        ? "The labels are already applied. Finish Apply before review approval or task completion."
        : "Apply writes the saved snapshot under the exclusive canonical writer. You can keep reviewing other rows while it runs.";
      const saveButton = document.getElementById("save-button");
      const saveNextButton = document.getElementById("save-next-button");
      if (saveButton) saveButton.textContent = directDeltaSave ? "Save direct delta" : "Save";
      if (saveNextButton) saveNextButton.textContent = directDeltaSave ? "Save direct delta + next" : "Save + Next";
      document.getElementById("summary").innerHTML = `
        <p><b>ROI</b> ${payload.roi_idx} / <b>${payload.frame_index_domain === "legacy_training_sample_row" ? "source training row" : "frame"}</b> ${payload.frame_idx}</p>
        <p><b>Position</b> ${state.position + 1} of ${state.total}</p>
        <p><b>Run</b> ${state.refined_run || ""}</p>
        <p><b>Edit storage</b> ${editStorage}</p>
        <p><b>Reason</b> ${payload.reason || ""}</p>
      `;
      renderMaskReapproval(state);
      refreshControls();
    }

    // Row numbers in prose: the first 20, then "and N more" (the server's
    // capped_row_list renders the same way; the structured lists stay whole).
    function cappedRowList(rows, limit=20) {
      const values = (Array.isArray(rows) ? rows : []).map((item) => String(item));
      const more = values.length - limit;
      return values.slice(0, limit).join(", ") + (more > 0 ? " and " + more + " more" : "");
    }

    // Labels derived from masks that were corrected afterwards: say so, and
    // offer re-approval against the corrected masks where it applies.
    function renderMaskReapproval(state) {
      const controls = document.getElementById("mask-reapproval-controls");
      if (!controls) return;
      const notice = state?.mask_derivation;
      // Said next to the ordinary review control before it is pressed.
      const approveWarning = document.getElementById("ordinary-approve-warning");
      if (approveWarning) {
        approveWarning.textContent = String(notice?.ordinary_approve_warning || "");
        approveWarning.hidden = !notice?.ordinary_approve_warning;
      }
      controls.hidden = !notice;
      if (!notice) return;
      const row = payload?.mask_reapproval_row;
      const emptyChannels = Array.isArray(row?.empty_channels) ? row.empty_channels : [];
      const rowLine = !row ? ""
        : row.error
          ? " This row could not be compared with its corrected masks: " + String(row.error)
          : " This row is outdated (" + (Array.isArray(row.channels) ? row.channels.join(", ") : "")
            + "); the corrected mask outline is drawn"
            + (emptyChannels.length ? "; corrected mask empty (erased) for " + emptyChannels.join(", ") : "")
            + (row.outline_unavailable
              ? ". The outline could not be drawn (" + String(row.outline_unavailable)
                + "), so this row is not counted as viewed"
              : "")
            + (row.served ? ". Viewing it records that you were shown these masks." : ".");
      // The state is built before this row is recorded as shown.
      const shownNow = row?.served ? Number(row.roi_idx) : null;
      const toView = Array.isArray(notice.rows_to_view)
        ? notice.rows_to_view.filter((item) => Number(item) !== shownNow) : null;
      const changedSince = Array.isArray(notice.rows_changed_since_viewed)
        ? notice.rows_changed_since_viewed.filter((item) => Number(item) !== shownNow) : [];
      const viewLine = !toView || notice.status !== "outdated" ? ""
        : (toView.length ? " Rows still to view (ROI): " + cappedRowList(toView) + "." : " You have viewed every outdated row.")
          + (changedSince.length ? " Masks changed since you viewed (ROI): " + cappedRowList(changedSince) + "; view them again." : "");
      const text = document.getElementById("mask-reapproval-notice");
      if (text) text.textContent = String(notice.message || "") + viewLine + rowLine;
      const button = document.getElementById("mask-reapproval-button");
      if (button) button.hidden = notice.status !== "outdated";
      const help = document.getElementById("mask-reapproval-help");
      if (help) {
        help.textContent = notice.status !== "outdated" ? ""
          : notice.reapproval_available
            ? "Re-approve after viewing every outdated row; the server refuses until you have seen each at its current masks."
            : "Available once the version is approved (now " + String(notice.review_state || "unset") + "): keep labeling, approve the version, then re-approve here.";
      }
    }

    async function reapproveAgainstMasks() {
      if (hasPendingCheckpointWork()) {
        setStatus(checkpointGuardMessage(), true);
        return;
      }
      if (!beginForeground()) return;
      try {
        const result = await api("/mask-reapproval", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({target_token: payload?.state?.target_token})
        });
        await loadCurrent();
        const count = Array.isArray(result.result?.reapproved_rows) ? result.result.reapproved_rows.length : 0;
        setStatus("Re-approved " + count + " row(s) against the corrected masks." + mutationStatusSuffix(result));
      } catch (error) {
        showOperatorSupport(error, "session_request_failed");
        const data = error?.apiData || {};
        const pending = [
          ...(Array.isArray(data.rows_not_viewed) ? data.rows_not_viewed : []),
          ...(Array.isArray(data.rows_changed_since_viewed) ? data.rows_changed_since_viewed : []),
        ].map((item) => item.roi_idx);
        if (pending.length) {
          setStatus("View these rows with the corrected mask outline first: ROI " + cappedRowList(pending) + ".", true);
        } else if (data.details) {
          setStatus(String(data.details), true);
        }
      } finally {
        endForeground();
      }
    }

    function adoptRoi(roi, responseState=null) {
      const previousActivePoint = activePoint;
      const nextState = responseState || roi?.state || {};
      payload = {...roi, state: nextState};
      points = decodeKeypoints(Array.isArray(payload.points) ? payload.points : []);
      notVisible = new Set(Array.isArray(payload.not_visible) ? payload.not_visible : []);
      savedPointsJson = editStateJson();
      const firstMissing = points.findIndex((_, index) => needsPlacing(index));
      activePoint = firstMissing >= 0
        ? firstMissing
        : previousActivePoint >= 0 && previousActivePoint < points.length
          ? previousActivePoint
          : -1;
      prepareImageSurface();
      renderSummary();
      renderPoints();
      draw();
      localGeneration += 1;
      checkpointStateGeneration += 1;
      refreshControls();
    }

    function mergeCheckpointState(state) {
      if (!payload || !state) return;
      const merged = {...(payload.state || {})};
      checkpointStateFields.forEach((name) => {
        if (Object.prototype.hasOwnProperty.call(state, name)) merged[name] = state[name];
      });
      payload.state = merged;
      checkpointStateGeneration += 1;
      renderSummary();
    }

    function captureLocalState() {
      return {
        generation: localGeneration,
        checkpointStateGeneration,
        foregroundOperationGeneration,
        targetToken: payload?.state?.target_token
      };
    }

    function canAdoptResponseRoi(captured, response) {
      return !response?.current_target_changed
        && localGeneration === captured.generation
        && payload?.state?.target_token === captured.targetToken;
    }

    function canMergeApplyState(captured) {
      return checkpointStateGeneration === captured.checkpointStateGeneration
        && foregroundOperationGeneration === captured.foregroundOperationGeneration;
    }

    async function api(path, options={}) {
      const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/keypoints${path}`, options);
      const data = await readApiPayload(response);
      if (!response.ok || !data.ok) {
        const failure = apiFailure(response, data, "session_request_failed");
        failure.apiData = data;
        throw failure;
      }
      return data;
    }

    async function loadCurrent() {
      try {
        const current = await api("/roi/current");
        adoptRoi(current, current.state);
        setStatus("Loaded.");
        return true;
      } catch (error) {
        showOperatorSupport(error, "session_request_failed");
        return false;
      }
    }

    async function nav(delta) {
      if (!confirmDiscardUnsaved(delta < 0 ? "go to the previous ROI" : "go to the next ROI")) {
        setStatus("Stayed on this ROI. Your unsaved changes are still here.");
        return;
      }
      if (!beginForeground()) return;
      try {
        await api("/nav", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({delta})
        });
        await loadCurrent();
      } catch (error) {
        showOperatorSupport(error, "session_request_failed");
      } finally {
        endForeground();
      }
    }

    function validateSavePoints() {
      const expectedCount = Array.isArray(payload?.labels) ? payload.labels.length : points.length;
      const allFinite = points.length > 0
        && points.length === expectedCount
        && points.every((point, index) => notVisible.has(index) || (Array.isArray(point)
          && point.length >= 2
          && Number.isFinite(point[0])
          && Number.isFinite(point[1])));
      if (!allFinite) throw new Error("Place every missing landmark before saving this row.");
    }

    function saveStatusText(response, savedRoiIdx, saveMode) {
      const result = response?.result || {};
      const state = response?.state || response?.roi?.state || payload?.state || {};
      const count = stateCount(state, "unapplied_session_edit_count");
      if (saveMode === "checkpoint_v1" && result.saved === true && result.applied === false) {
        return `Checkpoint saved for ROI ${savedRoiIdx}. ${count} checkpoint${count === 1 ? "" : "s"} pending Apply; canonical keypoints were not changed.`;
      }
      if (saveMode === "immutable_delta_direct_v1") {
        return `Saved ROI ${savedRoiIdx} directly to the immutable delta. The immutable base was not changed.`;
      }
      return `Saved ROI ${savedRoiIdx}.` + mutationStatusSuffix(response);
    }

    // The server's sentence for a row it saved as not usable for training
    // (``result.not_usable_notice.message``); empty when the save carries none.
    function notUsableNotice(response) {
      const message = response?.result?.not_usable_notice?.message;
      return typeof message === "string" ? message.trim() : "";
    }

    async function save(advance) {
      if (!beginForeground()) return;
      const captured = captureLocalState();
      const savedRoiIdx = payload?.roi_idx;
      const saveMode = supportsCheckpointSave() || isDirectDeltaSave()
        ? payload?.state?.save_mode
        : null;
      try {
        validateSavePoints();
        const sentPointsJson = editStateJson();
        const marked = notVisibleList();
        const result = await api("/save", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            points, advance, target_token: payload?.state?.target_token,
            ...(marked.length ? {not_visible: marked} : {})
          })
        });
        if (result.roi && canAdoptResponseRoi(captured, result)) {
          adoptRoi(result.roi, result.state || result.roi.state);
        } else if (result.roi) {
          mergeCheckpointState(result.state || result.roi.state);
        } else if (canAdoptResponseRoi(captured, result)) {
          // Compatibility with servers predating folded Save responses.
          await loadCurrent();
        } else {
          mergeCheckpointState(result.state);
        }
        // The row on screen is clean when it still holds exactly what was saved
        // (a reload after Save already set the baseline itself).
        if (editStateJson() === sentPointsJson) savedPointsJson = sentPointsJson;
        // Shown with the saved row's own status, which stays up after Save + Next.
        const notice = notUsableNotice(result);
        setStatus(
          saveStatusText(result, result.result?.roi_idx ?? savedRoiIdx, saveMode) + (notice ? " " + notice : ""),
          Boolean(notice)
        );
      } catch (error) {
        showOperatorSupport(error, "session_request_failed");
      } finally {
        endForeground();
      }
    }

    async function action(name) {
      if (!beginForeground()) return;
      const captured = captureLocalState();
      const savedRoiIdx = payload?.roi_idx;
      const saveMode = supportsCheckpointSave() || isDirectDeltaSave()
        ? payload?.state?.save_mode
        : null;
      try {
        const result = await api("/action", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({action: name, advance: true, target_token: payload?.state?.target_token})
        });
        if (result.roi && canAdoptResponseRoi(captured, result)) {
          adoptRoi(result.roi, result.state || result.roi.state);
        } else if (result.roi) {
          mergeCheckpointState(result.state || result.roi.state);
        } else if (canAdoptResponseRoi(captured, result)) {
          // Compatibility with servers predating folded action responses.
          await loadCurrent();
        } else {
          mergeCheckpointState(result.state);
        }
        const statusText = saveMode
          ? saveStatusText(result, result.result?.roi_idx ?? savedRoiIdx, saveMode)
          : "Applied " + name + "." + mutationStatusSuffix(result);
        setStatus(statusText);
      } catch (error) {
        showOperatorSupport(error, "session_request_failed");
      } finally {
        endForeground();
      }
    }

    async function setReviewStatus() {
      if (hasPendingCheckpointWork()) {
        setStatus(checkpointGuardMessage(), true);
        return;
      }
      if (!beginForeground()) return;
      try {
        const reviewState = document.getElementById("review-state").value;
        if (reviewState === currentReviewState()) {
          setStatus(`Review state is already ${reviewState}.`);
          return;
        }
        const result = await api("/review-status", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({state: reviewState, target_token: payload?.state?.target_token})
        });
        reviewSelectTouched = false;
        await loadCurrent();
        // An ordinary approval of outdated mask-derived labels is recorded,
        // but export still refuses them; say so instead of a plain success.
        const derivation = result?.state?.mask_derivation;
        const outdated = reviewState === "approved" && derivation && derivation.status !== "current"
          ? derivation : null;
        const outdatedNote = outdated ? " " + String(outdated.message || "") : "";
        setStatus((scopedReviewMessage(result) || (`Review state set to ${reviewState}.` + mutationStatusSuffix(result))) + outdatedNote, Boolean(outdated));
      } catch (error) {
        showOperatorSupport(error, "session_request_failed");
      } finally {
        endForeground();
      }
    }

    async function completeTask() {
      if (hasPendingCheckpointWork()) {
        setStatus(checkpointGuardMessage(), true);
        return;
      }
      if (!beginForeground()) return;
      try {
        const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/complete`, {method: "POST"});
        const data = await readApiPayload(response);
        if (!response.ok || !data.ok) throw apiFailure(response, data, "task_complete_failed");
        handleTaskCompletionSuccess(data);
      } catch (error) {
        showOperatorSupport(error, "task_complete_failed");
      } finally {
        endForeground();
      }
    }

    function newApplyId() {
      if (window.crypto && typeof window.crypto.randomUUID === "function") {
        return window.crypto.randomUUID();
      }
      return `keypoint-apply-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    }

    function chooseApplyAttempt() {
      if (uncertainApplyAttempt) return uncertainApplyAttempt;
      const recovered = recoveredApplyAttempt();
      if (recovered) return recovered;
      const snapshotDigest = payload?.state?.checkpoint_snapshot_sha256;
      if (!snapshotDigest || payload?.state?.apply_available !== true) return null;
      return {applyId: newApplyId(), snapshotDigest: String(snapshotDigest)};
    }

    function applyStatusText(response, effectiveState=payload?.state) {
      const result = response?.result || {};
      const count = Number(result.applied_checkpoint_count
        ?? (Array.isArray(result.rows) ? result.rows.length : 0));
      const appliedCount = Number.isFinite(count) ? count : 0;
      const remaining = stateCount(effectiveState, "unapplied_session_edit_count");
      const replay = result.already_applied === true ? " (confirmed from the earlier request)" : "";
      return `Applied ${appliedCount} saved checkpoint${appliedCount === 1 ? "" : "s"} to canonical keypoints${replay}. ${remaining} pending Apply.`;
    }

    // The sentence for an Apply that put an approved version back to needs
    // review (``result.review_reopened``); empty for any other Apply.
    function reviewReopenedNote(response) {
      const reopened = response?.result?.review_reopened;
      if (!reopened || reopened.state !== "needs_review") return "";
      const rows = Number(reopened.changed_row_count) || 0;
      return ` This keypoint version was approved; ${rows} edited row${rows === 1 ? "" : "s"} set its review back to needs_review. Approve it again when the edits are done.`;
    }

    async function applyCheckpoints() {
      if (foregroundBusy || applyBusy) return;
      const attempt = chooseApplyAttempt();
      if (!attempt) {
        setStatus("No saved checkpoint snapshot is ready to apply.", true);
        refreshControls();
        return;
      }
      const captured = captureLocalState();
      applyBusy = true;
      refreshControls();
      setStatus("Applying saved checkpoints in the background. You can keep reviewing other rows.");
      try {
        const response = await api("/apply", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            apply_id: attempt.applyId,
            checkpoint_snapshot_sha256: attempt.snapshotDigest,
            target_token: captured.targetToken
          })
        });
        if (response.result?.apply_id !== attempt.applyId
            || response.result?.checkpoint_snapshot_sha256 !== attempt.snapshotDigest) {
          throw new Error("Apply response did not match the requested ID and checkpoint snapshot.");
        }
        uncertainApplyAttempt = null;
        if (response.roi && canAdoptResponseRoi(captured, response)) {
          adoptRoi(response.roi, response.state || response.roi.state);
        } else if (canMergeApplyState(captured)) {
          // Applying is intentionally a background operation. Only its
          // checkpoint lifecycle fields may update a row edited since launch.
          mergeCheckpointState(response.state);
        }
        const reopenedNote = reviewReopenedNote(response);
        if (reopenedNote && payload?.state && response.state) {
          // The review control must show the stored state even when the row on
          // screen was edited since the Apply started and is not replaced.
          ["review_status", "task_review_scope"].forEach((name) => {
            if (Object.prototype.hasOwnProperty.call(response.state, name)) payload.state[name] = response.state[name];
          });
          syncReviewControl();
        }
        setStatus(applyStatusText(response, payload?.state) + reopenedNote, Boolean(reopenedNote));
      } catch (error) {
        const failureData = error?.apiData;
        const freshSnapshotRequired = failureData?.apply_retry_disposition === "fresh_snapshot_required"
          && failureData?.safe_prewrite_rejection === true
          && failureData?.retain_apply_id === false;
        if (freshSnapshotRequired) {
          uncertainApplyAttempt = null;
          if (canMergeApplyState(captured)) mergeCheckpointState(failureData.state);
        } else {
          // The server may have committed before the response was lost.
          // Retrying the exact ID/digest pair makes that outcome idempotent.
          uncertainApplyAttempt = attempt;
        }
        showOperatorSupport(error, "session_request_failed");
        setStatus(freshSnapshotRequired
          ? "The saved checkpoint snapshot changed before Apply wrote anything. Start Apply again with the current snapshot."
          : "Apply response was not confirmed. Retry Apply to reuse the same request ID and snapshot.", true);
      } finally {
        applyBusy = false;
        refreshControls();
      }
    }

    function canvasPoint(event) {
      return viewport.canvasPoint(event);
    }

    function canvasToImage(x, y) {
      return viewport.canvasToImage(x, y);
    }

    function imageToCanvas(x, y) {
      return viewport.imageToCanvas(x, y);
    }

    function nearestPoint(x, y) {
      let best = -1;
      let bestD = Infinity;
      points.forEach((point, index) => {
        const dx = Number(point[0]) - x;
        const dy = Number(point[1]) - y;
        const d = dx * dx + dy * dy;
        if (d < bestD) {
          bestD = d;
          best = index;
        }
      });
      const hitRadius = Math.max(8, canvas.width / 28) / viewport.view.scale;
      return bestD <= Math.pow(hitRadius, 2) ? best : -1;
    }

    function setActivePoint(index) {
      if (foregroundBusy || !points.length) return;
      activePoint = Math.max(0, Math.min(points.length - 1, index));
      renderPoints();
      draw();
      const label = payload?.labels?.[activePoint] || String(activePoint + 1);
      setStatus(`Selected ${label}.`);
    }

    function cycleActivePoint(delta) {
      if (foregroundBusy || !points.length) return;
      const current = activePoint >= 0 ? activePoint : 0;
      setActivePoint((current + delta + points.length) % points.length);
    }

    function resetPoints() {
      if (foregroundBusy || !payload) return;
      points = decodeKeypoints(payload.points);
      notVisible = new Set(Array.isArray(payload.not_visible) ? payload.not_visible : []);
      activePoint = points.findIndex((_, index) => needsPlacing(index));
      localGeneration += 1;
      renderPoints();
      draw();
      setStatus("Reset points from current ROI.");
    }

    // V marks the active point not visible (it is saved as NaN), or unmarks it.
    function toggleNotVisible() {
      if (foregroundBusy || !payload || activePoint < 0) return;
      if (payload.not_visible_supported !== true) {
        setStatus("This run cannot record a not-visible point; place every landmark.", true);
        return;
      }
      const label = payload.labels?.[activePoint] || String(activePoint + 1);
      if (notVisible.has(activePoint)) {
        notVisible.delete(activePoint);
        setStatus(`${label} unmarked; place it before saving.`);
      } else {
        notVisible.add(activePoint);
        points[activePoint] = [NaN, NaN];
        setStatus(`${label} marked not visible.`);
        const next = points.findIndex((_, index) => needsPlacing(index));
        if (next >= 0) activePoint = next;
      }
      localGeneration += 1;
      renderPoints();
      draw();
    }

    canvas.addEventListener("mousedown", (event) => {
      event.preventDefault();
      if (foregroundBusy) return;
      if (viewport.beginPan(event)) return;
      const [canvasX, canvasY] = canvasPoint(event);
      const [x, y] = canvasToImage(canvasX, canvasY);
      const nearest = nearestPoint(x, y);
      const placingMissing = activePoint >= 0 && needsPlacing(activePoint);
      if (nearest >= 0 && !placingMissing) {
        activePoint = nearest;
      }
      dragging = activePoint >= 0;
      if (dragging) {
        notVisible.delete(activePoint);
        points[activePoint] = [Math.max(0, Math.min(viewport.imageWidth - 1, x)), Math.max(0, Math.min(viewport.imageHeight - 1, y))];
        localGeneration += 1;
        renderPoints();
        draw();
      }
    });
    canvas.addEventListener("mousemove", (event) => {
      if (foregroundBusy) return;
      if (viewport.panMove(event)) return;
      const [canvasX, canvasY] = canvasPoint(event);
      if (!dragging || activePoint < 0) return;
      const [x, y] = canvasToImage(canvasX, canvasY);
      points[activePoint] = [Math.max(0, Math.min(viewport.imageWidth - 1, x)), Math.max(0, Math.min(viewport.imageHeight - 1, y))];
      localGeneration += 1;
      renderPoints();
      draw();
    });
    window.addEventListener("mouseup", () => { dragging = false; viewport.endPan(); });
    function selectPointRow(event) {
      if (foregroundBusy) return;
      if (event.type === "keydown" && event.key !== "Enter" && event.key !== " ") return;
      const row = event.target.closest("[data-point-index]");
      if (!row) return;
      event.preventDefault();
      setActivePoint(Number(row.dataset.pointIndex));
    }
    document.getElementById("points").addEventListener("click", selectPointRow);
    document.getElementById("points").addEventListener("keydown", selectPointRow);
    canvas.addEventListener("wheel", viewport.handleWheel, {passive: false});
    window.addEventListener("beforeunload", (event) => {
      if (!hasUnsavedEdits()) return;
      event.preventDefault();
      event.returnValue = "";
    });
    window.addEventListener("keydown", (event) => {
      const targetTag = event.target?.tagName?.toLowerCase();
      if (targetTag === "input" || targetTag === "textarea" || targetTag === "select") return;
      // Browser shortcuts (Ctrl/Cmd/Alt + key) are never editor hotkeys.
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (foregroundBusy) {
        event.preventDefault();
        return;
      }
      if (event.key === "f" || event.key === "F") { event.preventDefault(); fitView(); return; }
      if (event.key === "n") { event.preventDefault(); nav(1); return; }
      if (event.key === "p") { event.preventDefault(); nav(-1); return; }
      if (event.key === "s") { event.preventDefault(); save(false); return; }
      if (event.key === "S") { event.preventDefault(); save(true); return; }
      if (event.key === "t" || event.key === "T") {
        event.preventDefault();
        showText = !showText;
        draw();
        setStatus(showText ? "Keypoint labels shown." : "Keypoint labels hidden.");
        return;
      }
      if (event.key === "[") { event.preventDefault(); cycleActivePoint(-1); return; }
      if (event.key === "]") { event.preventDefault(); cycleActivePoint(1); return; }
      const digit = Number.parseInt(event.key, 10);
      if (Number.isInteger(digit) && digit >= 1 && digit <= 9) {
        event.preventDefault();
        const index = digit - 1;
        if (index < points.length) setActivePoint(index);
        return;
      }
      if (event.key === "0") {
        event.preventDefault();
        if (points.length >= 10) setActivePoint(9);
        return;
      }
      if (event.key === "r" || event.key === "R") { event.preventDefault(); resetPoints(); return; }
      if (event.key === "x" || event.key === "X") { event.preventDefault(); action("mark_no_keypoints"); return; }
      if (event.key === "v" || event.key === "V") { event.preventDefault(); toggleNotVisible(); return; }
    });
    loadCurrent();
