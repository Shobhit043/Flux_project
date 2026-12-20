import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  alignDimension,
  computeOutpaintDimensions,
  stripDataUrlPrefix,
} from "../src/utils/canvas.js";

describe("Frontend canvas & alignment helpers", () => {
  it("aligns dimensions to multiples of 16 within bounds", () => {
    assert.equal(alignDimension(513), 512);
    assert.equal(alignDimension(639), 640);
    assert.equal(alignDimension(100), 256);
    assert.equal(alignDimension(1600), 1024);
  });

  it("computes outpaint dimensions centered and aligned to 16", () => {
    const dims = computeOutpaintDimensions(512, 512, 25);
    assert.equal(dims.targetW, 640);
    assert.equal(dims.targetH, 640);
    assert.equal(dims.offsetX, 64);
    assert.equal(dims.offsetY, 64);
  });

  it("strips data URL prefixes cleanly", () => {
    assert.equal(stripDataUrlPrefix("data:image/png;base64,abc123"), "abc123");
    assert.equal(stripDataUrlPrefix("rawbase64"), "rawbase64");
  });
});
