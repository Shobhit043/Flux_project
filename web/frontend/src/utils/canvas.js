/**
 * Client-side canvas, dimension alignment, and mask encoding helpers.
 */

export function alignDimension(value, multiple = 16, minVal = 256, maxVal = 1024) {
  const clamped = Math.max(minVal, Math.min(maxVal, Math.round(Number(value) || minVal)));
  let aligned = Math.round(clamped / multiple) * multiple;
  aligned = Math.max(minVal, Math.min(maxVal, aligned));
  if (aligned % multiple !== 0) {
    aligned = Math.ceil(minVal / multiple) * multiple;
  }
  return aligned;
}

export function stripDataUrlPrefix(dataUrl) {
  if (typeof dataUrl !== "string") return "";
  const idx = dataUrl.indexOf(",");
  return dataUrl.startsWith("data:") && idx !== -1 ? dataUrl.slice(idx + 1) : dataUrl;
}

export function computeOutpaintDimensions(width, height, expansionPct, maxDim = 1024) {
  const rawW = width + Math.round((expansionPct * width) / 100);
  const rawH = height + Math.round((expansionPct * height) / 100);
  const targetW = alignDimension(rawW, 16, 256, maxDim);
  const targetH = alignDimension(rawH, 16, 256, maxDim);

  let innerW = width;
  let innerH = height;
  if (innerW > targetW || innerH > targetH) {
    const scale = Math.min(targetW / innerW, targetH / innerH) * (100 / (100 + expansionPct));
    innerW = Math.max(64, Math.floor(innerW * scale));
    innerH = Math.max(64, Math.floor(innerH * scale));
  }

  const offsetX = Math.floor((targetW - innerW) / 2);
  const offsetY = Math.floor((targetH - innerH) / 2);
  return { targetW, targetH, innerW, innerH, offsetX, offsetY };
}

export function loadImageFromFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      loadImageFromDataUrl(String(reader.result)).then(resolve, reject);
    };
    reader.onerror = () => reject(new Error("Could not read the selected file."));
    reader.readAsDataURL(file);
  });
}

export function loadImageFromDataUrl(dataUrl) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode the image."));
    img.src = dataUrl;
  });
}

/**
 * Invert painted strokes on an overlay mask canvas (keeps painted region, replaces everything else).
 */
export function invertMaskCanvas(maskCanvas) {
  const ctx = maskCanvas.getContext("2d");
  const imgData = ctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
  const { data } = imgData;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] > 0) {
      data[i] = 0;
      data[i + 1] = 0;
      data[i + 2] = 0;
      data[i + 3] = 0;
    } else {
      data[i] = 255;
      data[i + 1] = 59;
      data[i + 2] = 92;
      data[i + 3] = 184;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

/**
 * Convert an HTMLCanvasElement containing user brush strokes into a binary B&W PNG base64 string.
 */
export function exportBinaryMaskBase64(maskCanvas, targetWidth, targetHeight) {
  const srcCtx = maskCanvas.getContext("2d");
  const srcData = srcCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);

  let hasStroke = false;
  for (let i = 3; i < srcData.data.length; i += 4) {
    if (srcData.data[i] > 0) {
      hasStroke = true;
      break;
    }
  }
  if (!hasStroke) {
    throw new Error("Please paint a mask region on the image before running inpainting.");
  }

  const outCanvas = document.createElement("canvas");
  outCanvas.width = targetWidth;
  outCanvas.height = targetHeight;
  const outCtx = outCanvas.getContext("2d");
  outCtx.fillStyle = "#000000";
  outCtx.fillRect(0, 0, targetWidth, targetHeight);

  const tmpCanvas = document.createElement("canvas");
  tmpCanvas.width = maskCanvas.width;
  tmpCanvas.height = maskCanvas.height;
  const tmpCtx = tmpCanvas.getContext("2d");
  const binaryImg = tmpCtx.createImageData(maskCanvas.width, maskCanvas.height);
  for (let i = 0; i < srcData.data.length; i += 4) {
    const val = srcData.data[i + 3] > 0 ? 255 : 0;
    binaryImg.data[i] = val;
    binaryImg.data[i + 1] = val;
    binaryImg.data[i + 2] = val;
    binaryImg.data[i + 3] = 255;
  }
  tmpCtx.putImageData(binaryImg, 0, 0);

  outCtx.imageSmoothingEnabled = false;
  outCtx.drawImage(tmpCanvas, 0, 0, targetWidth, targetHeight);
  return stripDataUrlPrefix(outCanvas.toDataURL("image/png"));
}

export function exportAlignedImageBase64(imgElement, targetWidth, targetHeight) {
  const canvas = document.createElement("canvas");
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgElement, 0, 0, targetWidth, targetHeight);
  return stripDataUrlPrefix(canvas.toDataURL("image/png"));
}

export function buildOutpaintPayloads(imgElement, expansionPct) {
  const dims = computeOutpaintDimensions(
    imgElement.naturalWidth || imgElement.width,
    imgElement.naturalHeight || imgElement.height,
    expansionPct
  );

  const imgCanvas = document.createElement("canvas");
  imgCanvas.width = dims.targetW;
  imgCanvas.height = dims.targetH;
  const imgCtx = imgCanvas.getContext("2d");
  imgCtx.fillStyle = "#ffffff";
  imgCtx.fillRect(0, 0, dims.targetW, dims.targetH);
  imgCtx.drawImage(imgElement, dims.offsetX, dims.offsetY, dims.innerW, dims.innerH);

  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = dims.targetW;
  maskCanvas.height = dims.targetH;
  const maskCtx = maskCanvas.getContext("2d");
  maskCtx.fillStyle = "#ffffff";
  maskCtx.fillRect(0, 0, dims.targetW, dims.targetH);
  maskCtx.fillStyle = "#000000";
  maskCtx.fillRect(dims.offsetX, dims.offsetY, dims.innerW, dims.innerH);

  return {
    input_image: stripDataUrlPrefix(imgCanvas.toDataURL("image/png")),
    mask_image: stripDataUrlPrefix(maskCanvas.toDataURL("image/png")),
    width: dims.targetW,
    height: dims.targetH,
  };
}
