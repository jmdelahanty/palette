
    function createImageCanvasViewport(canvas, drawCallback, options={}) {
      const ctx = canvas.getContext("2d");
      const imageSurface = document.createElement("canvas");
      // Display-only copy of the image with contrast/brightness applied. The
      // stored pixels (imageSurface, and the ImageData the editor keeps) are
      // never changed, and overlays are drawn after it without adjustment.
      const displaySurface = document.createElement("canvas");
      let sourceImageData = null;
      let displayAdjust = {contrast: 1, brightness: 0};
      const view = {scale: 1, offsetX: 0, offsetY: 0};
      const minScale = Number(options.minScale || 1);
      const maxScale = Number(options.maxScale || 16);
      let panning = false;
      let panLast = [0, 0];
      let cursorBeforePan = "";

      function clamp(value, minValue, maxValue) {
        return Math.max(minValue, Math.min(maxValue, value));
      }

      function hasImage() {
        return imageSurface.width > 0 && imageSurface.height > 0;
      }

      function constrain() {
        if (!hasImage()) return;
        view.scale = clamp(view.scale, minScale, maxScale);
        const maxOffsetX = Math.max(0, imageSurface.width - canvas.width / view.scale);
        const maxOffsetY = Math.max(0, imageSurface.height - canvas.height / view.scale);
        view.offsetX = clamp(view.offsetX, 0, maxOffsetX);
        view.offsetY = clamp(view.offsetY, 0, maxOffsetY);
      }

      function fit(redraw=true) {
        view.scale = 1;
        view.offsetX = 0;
        view.offsetY = 0;
        if (redraw) drawCallback();
      }

      function setImageData(imageData, config={}) {
        const resetView = Boolean(config.resetView);
        const sizeChanged = imageSurface.width !== imageData.width || imageSurface.height !== imageData.height;
        canvas.width = imageData.width;
        canvas.height = imageData.height;
        imageSurface.width = imageData.width;
        imageSurface.height = imageData.height;
        imageSurface.getContext("2d").putImageData(imageData, 0, 0);
        sourceImageData = imageData;
        rebuildDisplaySurface();
        if (resetView || sizeChanged) fit(false);
        else constrain();
      }

      function displayAdjustIsIdentity() {
        return displayAdjust.contrast === 1 && displayAdjust.brightness === 0;
      }

      function rebuildDisplaySurface() {
        if (!sourceImageData || displayAdjustIsIdentity()) return;
        const lut = imageDisplayLookupTable(displayAdjust);
        const src = sourceImageData.data;
        const out = new ImageData(sourceImageData.width, sourceImageData.height);
        const dst = out.data;
        for (let i = 0; i < src.length; i += 4) {
          dst[i] = lut[src[i]];
          dst[i + 1] = lut[src[i + 1]];
          dst[i + 2] = lut[src[i + 2]];
          dst[i + 3] = src[i + 3];
        }
        displaySurface.width = out.width;
        displaySurface.height = out.height;
        displaySurface.getContext("2d").putImageData(out, 0, 0);
      }

      function setDisplayAdjust(adjust={}, redraw=true) {
        displayAdjust = normalizeImageDisplayAdjust(adjust);
        rebuildDisplaySurface();
        if (redraw) drawCallback();
      }

      function drawCanvas(sourceCanvas) {
        if (!hasImage()) return;
        constrain();
        ctx.drawImage(
          sourceCanvas,
          view.offsetX,
          view.offsetY,
          canvas.width / view.scale,
          canvas.height / view.scale,
          0,
          0,
          canvas.width,
          canvas.height
        );
      }

      function drawImage() {
        if (!hasImage()) return;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.imageSmoothingEnabled = false;
        drawCanvas(displayAdjustIsIdentity() ? imageSurface : displaySurface);
      }

      function canvasPoint(event) {
        const rect = canvas.getBoundingClientRect();
        return [
          (event.clientX - rect.left) * canvas.width / rect.width,
          (event.clientY - rect.top) * canvas.height / rect.height
        ];
      }

      function pointerEvent(event) {
        return event.touches && event.touches.length ? event.touches[0] : event;
      }

      function canvasToImage(x, y) {
        return [view.offsetX + x / view.scale, view.offsetY + y / view.scale];
      }

      function imageToCanvas(x, y) {
        return [(x - view.offsetX) * view.scale, (y - view.offsetY) * view.scale];
      }

      function shouldPan(event) {
        return event.button === 1 || (event.buttons & 4) === 4;
      }

      function beginPan(event) {
        if (!shouldPan(event)) return false;
        event.preventDefault();
        panLast = canvasPoint(pointerEvent(event));
        panning = true;
        cursorBeforePan = canvas.style.cursor;
        canvas.style.cursor = "grabbing";
        return true;
      }

      function panMove(event) {
        if (!panning) return false;
        event.preventDefault();
        const point = canvasPoint(pointerEvent(event));
        view.offsetX -= (point[0] - panLast[0]) / view.scale;
        view.offsetY -= (point[1] - panLast[1]) / view.scale;
        panLast = point;
        constrain();
        drawCallback();
        return true;
      }

      function endPan() {
        if (panning) {
          canvas.style.cursor = cursorBeforePan;
        }
        panning = false;
      }

      function handleWheel(event) {
        event.preventDefault();
        if (!hasImage()) return;
        const [canvasX, canvasY] = canvasPoint(pointerEvent(event));
        const [beforeX, beforeY] = canvasToImage(canvasX, canvasY);
        const factor = event.deltaY < 0 ? 1.2 : 1 / 1.2;
        view.scale = clamp(view.scale * factor, minScale, maxScale);
        view.offsetX = beforeX - canvasX / view.scale;
        view.offsetY = beforeY - canvasY / view.scale;
        constrain();
        drawCallback();
      }

      canvas.addEventListener("auxclick", (event) => {
        if (event.button === 1) event.preventDefault();
      });

      return {
        ctx,
        view,
        imageSurface,
        hasImage,
        setImageData,
        setDisplayAdjust,
        get displayAdjust() { return {...displayAdjust}; },
        drawImage,
        drawCanvas,
        canvasPoint,
        pointerEvent,
        canvasToImage,
        imageToCanvas,
        fit,
        constrain,
        beginPan,
        panMove,
        endPan,
        handleWheel,
        get imageWidth() { return imageSurface.width; },
        get imageHeight() { return imageSurface.height; }
      };
    }

    // Image display adjustment (contrast/brightness) shared by the editors.
    // Display only: it changes how the image is drawn on screen, never the
    // pixels the server sent, the labels, or anything saved.
    const IMAGE_DISPLAY_STORAGE_KEY = "palette.labeling.imageDisplay.v1";
    const IMAGE_DISPLAY_LIMITS = {contrast: [0.5, 4], brightness: [-100, 100]};

    function normalizeImageDisplayAdjust(adjust={}) {
      const pick = (key, fallback) => {
        const value = Number(adjust[key]);
        const [lo, hi] = IMAGE_DISPLAY_LIMITS[key];
        return Number.isFinite(value) ? Math.max(lo, Math.min(hi, value)) : fallback;
      };
      return {contrast: pick("contrast", 1), brightness: pick("brightness", 0)};
    }

    // Contrast scales around mid-grey (128); brightness then shifts by a
    // fixed number of grey levels. Result is clamped to 0..255.
    function imageDisplayLookupTable(adjust) {
      const {contrast, brightness} = normalizeImageDisplayAdjust(adjust);
      const lut = new Uint8ClampedArray(256);
      for (let v = 0; v < 256; v++) lut[v] = Math.round((v - 128) * contrast + 128 + brightness);
      return lut;
    }

    function loadImageDisplayAdjust() {
      try {
        const raw = window.localStorage && window.localStorage.getItem(IMAGE_DISPLAY_STORAGE_KEY);
        return normalizeImageDisplayAdjust(raw ? JSON.parse(raw) : {});
      } catch (error) {
        return normalizeImageDisplayAdjust({});
      }
    }

    function storeImageDisplayAdjust(adjust) {
      try {
        if (window.localStorage) window.localStorage.setItem(IMAGE_DISPLAY_STORAGE_KEY, JSON.stringify(adjust));
      } catch (error) {
        // Private browsing or storage disabled: the setting lasts for this page only.
      }
    }

    // Wires the "Image display" controls (if the page has them) to a viewport.
    // The setting is kept in this browser so it carries across rows and tasks.
    function attachImageDisplayControls(viewport) {
      const contrast = document.getElementById("image-contrast");
      const brightness = document.getElementById("image-brightness");
      const reset = document.getElementById("image-display-reset");
      if (!contrast || !brightness) return null;
      const contrastLabel = document.getElementById("image-contrast-label");
      const brightnessLabel = document.getElementById("image-brightness-label");

      function show(adjust) {
        contrast.value = String(adjust.contrast);
        brightness.value = String(adjust.brightness);
        if (contrastLabel) contrastLabel.textContent = adjust.contrast.toFixed(2) + "\u00d7";
        if (brightnessLabel) brightnessLabel.textContent = (adjust.brightness > 0 ? "+" : "") + String(adjust.brightness);
      }

      function apply(adjust) {
        const normalized = normalizeImageDisplayAdjust(adjust);
        show(normalized);
        storeImageDisplayAdjust(normalized);
        viewport.setDisplayAdjust(normalized);
      }

      const onInput = () => apply({contrast: contrast.value, brightness: brightness.value});
      contrast.addEventListener("input", onInput);
      brightness.addEventListener("input", onInput);
      // Hand focus back after a mouse drag so the editor's keyboard shortcuts
      // work again; keyboard users keep focus to step with the arrow keys.
      const releaseFocus = (event) => event.currentTarget.blur();
      contrast.addEventListener("pointerup", releaseFocus);
      brightness.addEventListener("pointerup", releaseFocus);
      if (reset) reset.addEventListener("click", () => apply({contrast: 1, brightness: 0}));

      const initial = loadImageDisplayAdjust();
      show(initial);
      viewport.setDisplayAdjust(initial, false);
      return {apply};
    }
