/* OceanInsight — camera capture.
   A USB microscope presents itself to the browser as an ordinary UVC camera,
   so getUserMedia is all that is needed.  Everything degrades to "no camera
   source" rather than throwing. */
(function (global) {
  "use strict";

  class Camera {
    constructor() {
      this.stream = null;
      this.deviceId = null;
    }

    get supported() {
      return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
    }

    get active() {
      return !!this.stream;
    }

    async devices() {
      if (!this.supported || !navigator.mediaDevices.enumerateDevices) return [];
      try {
        const all = await navigator.mediaDevices.enumerateDevices();
        return all.filter((d) => d.kind === "videoinput");
      } catch (_) {
        return [];
      }
    }

    async start(videoEl, deviceId) {
      if (!this.supported) {
        throw new Error("This browser does not expose camera access (getUserMedia). " +
          "On Windows, use Chrome or Edge over http://127.0.0.1 or HTTPS.");
      }
      await this.stop();
      const constraints = {
        audio: false,
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }
          : { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } },
      };
      try {
        this.stream = await navigator.mediaDevices.getUserMedia(constraints);
      } catch (err) {
        const map = {
          NotAllowedError: "Camera permission was denied. Allow camera access for this site and try again.",
          NotFoundError: "No camera or USB microscope was found on this machine.",
          NotReadableError: "The camera is already in use by another application.",
          OverconstrainedError: "The selected camera could not be opened with these settings.",
          SecurityError: "Camera access needs a secure context — use http://127.0.0.1 or HTTPS.",
        };
        throw new Error(map[err.name] || `Camera error: ${err.message || err.name}`);
      }
      this.deviceId = deviceId || null;
      videoEl.srcObject = this.stream;
      videoEl.hidden = false;
      await videoEl.play().catch(() => {});
      return this.stream;
    }

    async stop(videoEl) {
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      if (videoEl) {
        videoEl.srcObject = null;
        videoEl.hidden = true;
      }
    }

    /** Grab the current frame as a PNG Blob (full sensor resolution). */
    capture(videoEl) {
      return new Promise((resolve, reject) => {
        const w = videoEl.videoWidth, h = videoEl.videoHeight;
        if (!w || !h) { reject(new Error("The camera has not produced a frame yet.")); return; }
        const canvas = document.createElement("canvas");
        canvas.width = w; canvas.height = h;
        canvas.getContext("2d").drawImage(videoEl, 0, 0, w, h);
        canvas.toBlob((blob) => {
          if (blob) resolve(blob);
          else reject(new Error("Could not encode the captured frame."));
        }, "image/png");
      });
    }
  }

  global.OICamera = Camera;
})(window);
