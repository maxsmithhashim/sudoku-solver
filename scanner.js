/* Browser-only Sudoku photo scanner:
 * 1. Adaptive threshold + connected components + convex hull to find the 4 grid corners
 * 2. Exact 3x3 homography perspective transform to straighten the grid into 450x450
 * 3. 9x9 grid periodicity verification so non-Sudoku photos are rejected
 * 4. Per-cell ink extraction with border-line removal and 28x28 normalization
 * 5. Compact pure-JS CNN inference (digit-model.bin, trained on MNIST + printed fonts)
 */
(function () {
  "use strict";

  const WARP_SIZE = 450; // 9 cells x 50px
  const CELL_SIZE = 50;
  const MAX_WORK_DIM = 1100;

  let cachedModel = null;
  let modelPromise = null;

  async function loadModel() {
    if (cachedModel) return cachedModel;
    if (modelPromise) return modelPromise;

    modelPromise = (async function () {
      const resp = await fetch("digit-model.bin");
      if (!resp.ok) {
        throw new Error("Could not load digit recognition model (" + resp.status + ")");
      }
      const buf = await resp.arrayBuffer();
      const view = new DataView(buf);
      const metaLen = view.getUint32(0, true);
      const metaStr = new TextDecoder("utf-8").decode(new Uint8Array(buf, 4, metaLen));
      const meta = JSON.parse(metaStr);
      const payloadBase = 4 + metaLen;

      const layers = {};
      for (let i = 0; i < meta.length; i++) {
        const m = meta[i];
        const qWeights = new Int8Array(buf, payloadBase + m.wOffset, m.wLen);
        const weights = new Float32Array(m.wLen);
        const scale = m.scale;
        for (let k = 0; k < m.wLen; k++) {
          weights[k] = qWeights[k] * scale;
        }
        const biases = new Float32Array(buf, payloadBase + m.bOffset, m.bLen / 4);
        layers[m.name] = { shape: m.shape, weights: weights, biases: biases };
      }
      cachedModel = layers;
      return layers;
    })();

    try {
      return await modelPromise;
    } catch (err) {
      modelPromise = null;
      throw err;
    }
  }

  /* ---------------- Pure-JS CNN Forward Pass ---------------- */

  function conv2dReluMaxPool2(input, inC, H, W, layer) {
    const outC = layer.shape[0];
    const weights = layer.weights;
    const biases = layer.biases;
    const outH = H >> 1;
    const outW = W >> 1;
    const out = new Float32Array(outC * outH * outW);
    const convPlane = new Float32Array(H * W);

    for (let oc = 0; oc < outC; oc++) {
      convPlane.fill(biases[oc]);
      const ocBase = oc * inC * 9;

      for (let ic = 0; ic < inC; ic++) {
        const inBase = ic * H * W;
        const kBase = ocBase + ic * 9;
        const k00 = weights[kBase],
          k01 = weights[kBase + 1],
          k02 = weights[kBase + 2];
        const k10 = weights[kBase + 3],
          k11 = weights[kBase + 4],
          k12 = weights[kBase + 5];
        const k20 = weights[kBase + 6],
          k21 = weights[kBase + 7],
          k22 = weights[kBase + 8];

        for (let y = 0; y < H; y++) {
          const yOff = y * W;
          const rowM1 = y > 0 ? inBase + (y - 1) * W : -1;
          const row0 = inBase + y * W;
          const rowP1 = y + 1 < H ? inBase + (y + 1) * W : -1;

          for (let x = 0; x < W; x++) {
            let sum = 0;
            if (rowM1 >= 0) {
              if (x > 0) sum += input[rowM1 + x - 1] * k00;
              sum += input[rowM1 + x] * k01;
              if (x + 1 < W) sum += input[rowM1 + x + 1] * k02;
            }
            if (x > 0) sum += input[row0 + x - 1] * k10;
            sum += input[row0 + x] * k11;
            if (x + 1 < W) sum += input[row0 + x + 1] * k12;
            if (rowP1 >= 0) {
              if (x > 0) sum += input[rowP1 + x - 1] * k20;
              sum += input[rowP1 + x] * k21;
              if (x + 1 < W) sum += input[rowP1 + x + 1] * k22;
            }
            convPlane[yOff + x] += sum;
          }
        }
      }

      // ReLU + 2x2 MaxPool (stride 2, floor size matching PyTorch MaxPool2d(2))
      const outBase = oc * outH * outW;
      for (let oy = 0; oy < outH; oy++) {
        const r0 = (oy * 2) * W;
        const r1 = (oy * 2 + 1) * W;
        const oRow = outBase + oy * outW;
        for (let ox = 0; ox < outW; ox++) {
          const c0 = ox * 2;
          let m = convPlane[r0 + c0];
          const v1 = convPlane[r0 + c0 + 1];
          const v2 = convPlane[r1 + c0];
          const v3 = convPlane[r1 + c0 + 1];
          if (v1 > m) m = v1;
          if (v2 > m) m = v2;
          if (v3 > m) m = v3;
          out[oRow + ox] = m > 0 ? m : 0;
        }
      }
    }
    return out;
  }

  function linearLayer(input, layer, relu) {
    const outDim = layer.shape[0];
    const inDim = layer.shape[1];
    const weights = layer.weights;
    const biases = layer.biases;
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let sum = biases[o];
      const base = o * inDim;
      for (let i = 0; i < inDim; i++) {
        sum += input[i] * weights[base + i];
      }
      out[o] = relu && sum < 0 ? 0 : sum;
    }
    return out;
  }

  function predictDigit(model, img28) {
    let x = conv2dReluMaxPool2(img28, 1, 28, 28, model.conv1); // 16 x 14 x 14
    x = conv2dReluMaxPool2(x, 16, 14, 14, model.conv2); // 32 x 7 x 7
    x = conv2dReluMaxPool2(x, 32, 7, 7, model.conv3); // 48 x 3 x 3 = 432
    x = linearLayer(x, model.fc1, true); // 64
    const logits = linearLayer(x, model.fc2, false); // 10 (0=empty, 1..9=digits)

    let maxLogit = logits[0];
    for (let i = 1; i < 10; i++) {
      if (logits[i] > maxLogit) maxLogit = logits[i];
    }
    let expSum = 0;
    const probs = new Float32Array(10);
    for (let i = 0; i < 10; i++) {
      probs[i] = Math.exp(logits[i] - maxLogit);
      expSum += probs[i];
    }
    let bestClass = 0;
    let bestProb = 0;
    for (let i = 0; i < 10; i++) {
      probs[i] /= expSum;
      if (probs[i] > bestProb) {
        bestProb = probs[i];
        bestClass = i;
      }
    }
    return { digit: bestClass, confidence: bestProb, probs: probs };
  }

  /* ---------------- Image Loading & Grayscale ---------------- */

  async function loadImageToGray(file) {
    let source;
    let w, h;
    let cleanup = null;

    if (typeof createImageBitmap === "function") {
      try {
        source = await createImageBitmap(file);
        w = source.width;
        h = source.height;
        cleanup = function () {
          if (source && typeof source.close === "function") source.close();
        };
      } catch (_) {
        source = null;
      }
    }

    if (!source) {
      const url = URL.createObjectURL(file);
      source = await new Promise(function (resolve, reject) {
        const img = new Image();
        img.onload = function () {
          resolve(img);
        };
        img.onerror = function () {
          reject(new Error("Could not decode image file."));
        };
        img.src = url;
      });
      w = source.naturalWidth || source.width;
      h = source.naturalHeight || source.height;
      cleanup = function () {
        URL.revokeObjectURL(url);
      };
    }

    const scale = Math.min(1, MAX_WORK_DIM / Math.max(w, h));
    const dw = Math.max(1, Math.round(w * scale));
    const dh = Math.max(1, Math.round(h * scale));

    const canvas = document.createElement("canvas");
    canvas.width = dw;
    canvas.height = dh;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(source, 0, 0, dw, dh);
    if (cleanup) cleanup();

    const rgba = ctx.getImageData(0, 0, dw, dh).data;
    const gray = new Uint8Array(dw * dh);
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
      gray[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
    }
    return { gray: gray, width: dw, height: dh };
  }

  /* ---------------- Adaptive Threshold (Integral Image) ---------------- */

  function computeIntegral(gray, w, h) {
    const stride = w + 1;
    const integ = new Float64Array(stride * (h + 1));
    for (let y = 0; y < h; y++) {
      let rowSum = 0;
      const gRow = y * w;
      const iPrev = y * stride;
      const iCur = (y + 1) * stride;
      for (let x = 0; x < w; x++) {
        rowSum += gray[gRow + x];
        integ[iCur + x + 1] = integ[iPrev + x + 1] + rowSum;
      }
    }
    return integ;
  }

  function adaptiveThreshold(gray, integ, w, h, radius, C) {
    const stride = w + 1;
    const bin = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const y0 = y - radius < 0 ? 0 : y - radius;
      const y1 = y + radius >= h ? h - 1 : y + radius;
      const r0 = y0 * stride;
      const r1 = (y1 + 1) * stride;
      const rowOff = y * w;
      for (let x = 0; x < w; x++) {
        const x0 = x - radius < 0 ? 0 : x - radius;
        const x1 = x + radius >= w ? w - 1 : x + radius;
        const area = (y1 - y0 + 1) * (x1 - x0 + 1);
        const sum =
          integ[r1 + x1 + 1] -
          integ[r0 + x1 + 1] -
          integ[r1 + x0] +
          integ[r0 + x0];
        if (gray[rowOff + x] * area < sum - C * area) {
          bin[rowOff + x] = 1;
        }
      }
    }
    return bin;
  }

  function dilate3x3(bin, w, h) {
    const out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y + 1 < h ? y + 1 : h - 1;
      for (let x = 0; x < w; x++) {
        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x + 1 < w ? x + 1 : w - 1;
        let found = 0;
        for (let yy = y0; yy <= y1 && !found; yy++) {
          const row = yy * w;
          for (let xx = x0; xx <= x1; xx++) {
            if (bin[row + xx]) {
              found = 1;
              break;
            }
          }
        }
        out[y * w + x] = found;
      }
    }
    return out;
  }

  /* ---------------- Connected Components & Quad Detection ---------------- */

  function findCandidateComponents(bin, w, h) {
    const visited = new Uint8Array(w * h);
    const queue = new Int32Array(w * h);
    const imgArea = w * h;
    const minBboxArea = imgArea * 0.04;
    const candidates = [];

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (!bin[idx] || visited[idx]) continue;

        let head = 0;
        let tail = 0;
        queue[tail++] = idx;
        visited[idx] = 1;

        let minX = x,
          maxX = x,
          minY = y,
          maxY = y;
        let count = 0;

        while (head < tail) {
          const cur = queue[head++];
          const cy = (cur / w) | 0;
          const cx = cur - cy * w;
          count++;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          if (cx > 0 && bin[cur - 1] && !visited[cur - 1]) {
            visited[cur - 1] = 1;
            queue[tail++] = cur - 1;
          }
          if (cx + 1 < w && bin[cur + 1] && !visited[cur + 1]) {
            visited[cur + 1] = 1;
            queue[tail++] = cur + 1;
          }
          if (cy > 0 && bin[cur - w] && !visited[cur - w]) {
            visited[cur - w] = 1;
            queue[tail++] = cur - w;
          }
          if (cy + 1 < h && bin[cur + w] && !visited[cur + w]) {
            visited[cur + w] = 1;
            queue[tail++] = cur + w;
          }
        }

        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        const bboxArea = bw * bh;
        const aspect = bw / bh;

        if (
          bboxArea >= minBboxArea &&
          count >= (bw + bh) * 1.5 &&
          aspect >= 0.45 &&
          aspect <= 2.2
        ) {
          // Keep boundary points for convex hull
          const boundary = [];
          for (let i = 0; i < tail; i++) {
            const p = queue[i];
            const py = (p / w) | 0;
            const px = p - py * w;
            if (
              px === 0 ||
              px === w - 1 ||
              py === 0 ||
              py === h - 1 ||
              !bin[p - 1] ||
              !bin[p + 1] ||
              !bin[p - w] ||
              !bin[p + w]
            ) {
              boundary.push({ x: px, y: py });
            }
          }
          candidates.push({
            bboxArea: bboxArea,
            count: count,
            minX: minX,
            minY: minY,
            maxX: maxX,
            maxY: maxY,
            boundary: boundary,
          });
        }
      }
    }

    candidates.sort(function (a, b) {
      return b.bboxArea - a.bboxArea;
    });
    return candidates.slice(0, 6);
  }

  function cross(o, a, b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  }

  function convexHull(points) {
    if (points.length <= 3) return points.slice();
    const pts = points.slice().sort(function (a, b) {
      return a.x !== b.x ? a.x - b.x : a.y - b.y;
    });
    const lower = [];
    for (let i = 0; i < pts.length; i++) {
      while (
        lower.length >= 2 &&
        cross(lower[lower.length - 2], lower[lower.length - 1], pts[i]) <= 0
      ) {
        lower.pop();
      }
      lower.push(pts[i]);
    }
    const upper = [];
    for (let i = pts.length - 1; i >= 0; i--) {
      while (
        upper.length >= 2 &&
        cross(upper[upper.length - 2], upper[upper.length - 1], pts[i]) <= 0
      ) {
        upper.pop();
      }
      upper.push(pts[i]);
    }
    lower.pop();
    upper.pop();
    return lower.concat(upper);
  }

  function dist(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  function triArea(a, b, c) {
    return Math.abs(cross(a, b, c)) * 0.5;
  }

  function quadFromHull(hull) {
    if (hull.length < 4) return null;

    // Simplify hull to at most ~32 well-spaced vertices
    let perim = 0;
    for (let i = 0; i < hull.length; i++) {
      perim += dist(hull[i], hull[(i + 1) % hull.length]);
    }
    const minStep = perim * 0.015;
    let pts = [hull[0]];
    for (let i = 1; i < hull.length; i++) {
      if (dist(pts[pts.length - 1], hull[i]) >= minStep) {
        pts.push(hull[i]);
      }
    }
    if (pts.length > 36) {
      const step = pts.length / 36;
      const reduced = [];
      for (let i = 0; i < 36; i++) reduced.push(pts[Math.floor(i * step)]);
      pts = reduced;
    }
    const n = pts.length;
    if (n < 4) return null;

    // Find 4 vertices on convex polygon maximizing quad area.
    // For each diagonal (i, k), optimal j in (i..k) and l in (k..i) are found cleanly.
    let bestArea = -1;
    let bestQuad = null;

    for (let i = 0; i < n; i++) {
      let j = (i + 1) % n;
      let l = (i + 3) % n;
      for (let k = i + 2; k < n; k++) {
        // Advance j to maximize triArea(i, j, k)
        while ((j + 1) % n !== k) {
          const nextJ = (j + 1) % n;
          if (triArea(pts[i], pts[nextJ], pts[k]) >= triArea(pts[i], pts[j], pts[k])) {
            j = nextJ;
          } else {
            break;
          }
        }
        // Advance l to maximize triArea(k, l, i)
        if (l === k) l = (k + 1) % n;
        while ((l + 1) % n !== i) {
          const nextL = (l + 1) % n;
          if (triArea(pts[k], pts[nextL], pts[i]) >= triArea(pts[k], pts[l], pts[i])) {
            l = nextL;
          } else {
            break;
          }
        }
        if (j !== i && j !== k && l !== k && l !== i) {
          const area = triArea(pts[i], pts[j], pts[k]) + triArea(pts[k], pts[l], pts[i]);
          if (area > bestArea) {
            bestArea = area;
            bestQuad = [pts[i], pts[j], pts[k], pts[l]];
          }
        }
      }
    }

    if (!bestQuad) return null;
    return orderCorners(bestQuad);
  }

  function orderCorners(pts) {
    // Compute centroid and sort clockwise in image coords (y down)
    let cx = 0,
      cy = 0;
    for (let i = 0; i < 4; i++) {
      cx += pts[i].x;
      cy += pts[i].y;
    }
    cx /= 4;
    cy /= 4;

    const sorted = pts.slice().sort(function (a, b) {
      return Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx);
    });

    // Rotate so index 0 is Top-Left (minimum x + y)
    let tlIdx = 0;
    let minSum = Infinity;
    for (let i = 0; i < 4; i++) {
      const s = sorted[i].x + sorted[i].y;
      if (s < minSum) {
        minSum = s;
        tlIdx = i;
      }
    }
    return [
      sorted[tlIdx],
      sorted[(tlIdx + 1) % 4],
      sorted[(tlIdx + 2) % 4],
      sorted[(tlIdx + 3) % 4],
    ];
  }

  function isValidQuad(quad, imgArea) {
    const [tl, tr, br, bl] = quad;
    const area = triArea(tl, tr, br) + triArea(tl, br, bl);
    if (area < imgArea * 0.04) return false;

    const sTop = dist(tl, tr);
    const sRight = dist(tr, br);
    const sBottom = dist(br, bl);
    const sLeft = dist(bl, tl);
    const minS = Math.min(sTop, sRight, sBottom, sLeft);
    const maxS = Math.max(sTop, sRight, sBottom, sLeft);
    if (minS < 40 || maxS / minS > 2.6) return false;

    // Check interior angles are reasonably rectangular (45..135 deg)
    const corners = [tl, tr, br, bl];
    for (let i = 0; i < 4; i++) {
      const prev = corners[(i + 3) % 4];
      const cur = corners[i];
      const next = corners[(i + 1) % 4];
      const v1x = prev.x - cur.x,
        v1y = prev.y - cur.y;
      const v2x = next.x - cur.x,
        v2y = next.y - cur.y;
      const dot = v1x * v2x + v1y * v2y;
      const cos = dot / (Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y) + 1e-9);
      if (Math.abs(cos) > 0.72) return false; // outside ~44..136 degrees
    }
    return true;
  }

  /* ---------------- Homography & Perspective Warp ---------------- */

  function solveHomography(srcPts, dstPts) {
    // Solves dst -> src mapping so we can sample src for every dst pixel
    // Matrix A (8x8) * h = b
    const A = [];
    const b = [];
    for (let i = 0; i < 4; i++) {
      const x = dstPts[i].x,
        y = dstPts[i].y;
      const u = srcPts[i].x,
        v = srcPts[i].y;
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
      b.push(u);
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
      b.push(v);
    }

    // Gaussian elimination with partial pivoting
    const n = 8;
    for (let col = 0; col < n; col++) {
      let pivot = col;
      for (let row = col + 1; row < n; row++) {
        if (Math.abs(A[row][col]) > Math.abs(A[pivot][col])) pivot = row;
      }
      if (Math.abs(A[pivot][col]) < 1e-12) return null;
      const tmpRow = A[col];
      A[col] = A[pivot];
      A[pivot] = tmpRow;
      const tmpB = b[col];
      b[col] = b[pivot];
      b[pivot] = tmpB;

      const div = A[col][col];
      for (let j = col; j < n; j++) A[col][j] /= div;
      b[col] /= div;

      for (let row = 0; row < n; row++) {
        if (row === col) continue;
        const factor = A[row][col];
        for (let j = col; j < n; j++) A[row][j] -= factor * A[col][j];
        b[row] -= factor * b[col];
      }
    }
    return [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], 1];
  }

  function warpPerspective(gray, w, h, quad, size) {
    const dst = [
      { x: 0, y: 0 },
      { x: size - 1, y: 0 },
      { x: size - 1, y: size - 1 },
      { x: 0, y: size - 1 },
    ];
    const H = solveHomography(quad, dst);
    if (!H) return null;

    const out = new Uint8Array(size * size);
    const h0 = H[0],
      h1 = H[1],
      h2 = H[2];
    const h3 = H[3],
      h4 = H[4],
      h5 = H[5];
    const h6 = H[6],
      h7 = H[7];

    for (let y = 0; y < size; y++) {
      const rowOff = y * size;
      for (let x = 0; x < size; x++) {
        const denom = h6 * x + h7 * y + 1;
        const sx = (h0 * x + h1 * y + h2) / denom;
        const sy = (h3 * x + h4 * y + h5) / denom;
        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) {
          out[rowOff + x] = 255;
          continue;
        }
        const fx = sx - x0;
        const fy = sy - y0;
        const idx = y0 * w + x0;
        const v00 = gray[idx];
        const v10 = gray[idx + 1];
        const v01 = gray[idx + w];
        const v11 = gray[idx + w + 1];
        const top = v00 + (v10 - v00) * fx;
        const bot = v01 + (v11 - v01) * fx;
        out[rowOff + x] = Math.round(top + (bot - top) * fy);
      }
    }
    return out;
  }

  /* ---------------- 9x9 Grid Verification ---------------- */

  function scoreSudokuGrid(warped, size) {
    // Check how strongly internal grid lines appear near i * (size / 9) for i = 1..8
    const integ = computeIntegral(warped, size, size);
    const bin = adaptiveThreshold(warped, integ, size, size, 11, 8);

    const rowDens = new Float32Array(size);
    const colDens = new Float32Array(size);
    for (let y = 0; y < size; y++) {
      let rs = 0;
      const off = y * size;
      for (let x = 0; x < size; x++) {
        const v = bin[off + x];
        rs += v;
        colDens[x] += v;
      }
      rowDens[y] = rs / size;
    }
    for (let x = 0; x < size; x++) colDens[x] /= size;

    const step = size / 9;
    let hHits = 0;
    let vHits = 0;
    let scoreSum = 0;

    for (let i = 1; i <= 8; i++) {
      const center = Math.round(i * step);
      let maxH = 0;
      let maxV = 0;
      for (let d = -6; d <= 6; d++) {
        const p = center + d;
        if (p >= 0 && p < size) {
          if (rowDens[p] > maxH) maxH = rowDens[p];
          if (colDens[p] > maxV) maxV = colDens[p];
        }
      }
      // Compare against mid-cell baseline
      const midBefore = Math.round((i - 0.5) * step);
      const midAfter = Math.round((i + 0.5) * step);
      const baseH = (rowDens[midBefore] + rowDens[midAfter]) * 0.5;
      const baseV = (colDens[midBefore] + colDens[midAfter]) * 0.5;

      if (maxH >= 0.25 && maxH > baseH + 0.12) {
        hHits++;
        scoreSum += maxH - baseH;
      }
      if (maxV >= 0.25 && maxV > baseV + 0.12) {
        vHits++;
        scoreSum += maxV - baseV;
      }
    }

    // Require clear 9x9 line structure on both axes
    if (hHits < 5 || vHits < 5) return 0;
    return (hHits + vHits) * 10 + scoreSum * 20;
  }

  function findBestGrid(gray, w, h) {
    const integ = computeIntegral(gray, w, h);
    const radius = Math.max(9, Math.round(Math.min(w, h) / 36));
    const cValues = [10, 6, 16];
    const imgArea = w * h;

    let bestWarped = null;
    let bestScore = 0;

    for (let ci = 0; ci < cValues.length; ci++) {
      const bin = adaptiveThreshold(gray, integ, w, h, radius, cValues[ci]);
      const dilated = dilate3x3(bin, w, h);
      const candidates = findCandidateComponents(dilated, w, h);

      for (let i = 0; i < candidates.length; i++) {
        const hull = convexHull(candidates[i].boundary);
        const quad = quadFromHull(hull);
        if (!quad || !isValidQuad(quad, imgArea)) continue;
        const warped = warpPerspective(gray, w, h, quad, WARP_SIZE);
        if (!warped) continue;
        const score = scoreSudokuGrid(warped, WARP_SIZE);
        if (score > bestScore) {
          bestScore = score;
          bestWarped = warped;
        }
      }
      if (bestScore >= 130) break; // Strong 9x9 match found
    }

    return bestWarped;
  }

  /* ---------------- Cell Extraction & 28x28 Normalization ---------------- */

  function extractCellTensor(warped, row, col) {
    const S = CELL_SIZE;
    const xStart = col * S;
    const yStart = row * S;

    // Copy 50x50 cell grayscale
    const cell = new Uint8Array(S * S);
    const innerVals = [];
    for (let y = 0; y < S; y++) {
      const srcOff = (yStart + y) * WARP_SIZE + xStart;
      const dstOff = y * S;
      for (let x = 0; x < S; x++) {
        const v = warped[srcOff + x];
        cell[dstOff + x] = v;
        if (x >= 7 && x < S - 7 && y >= 7 && y < S - 7) {
          innerVals.push(v);
        }
      }
    }

    innerVals.sort(function (a, b) {
      return a - b;
    });
    const p10 = innerVals[Math.floor(innerVals.length * 0.05)];
    const p85 = innerVals[Math.floor(innerVals.length * 0.85)];
    const contrast = p85 - p10;
    if (contrast < 28) return null; // Uniform empty cell

    const thresh = p85 - Math.max(22, contrast * 0.45);
    const bin = new Uint8Array(S * S);
    for (let i = 0; i < S * S; i++) {
      if (cell[i] < thresh) bin[i] = 1;
    }

    // Connected components inside cell to isolate digit and drop grid lines/specks
    const visited = new Uint8Array(S * S);
    const queue = new Int32Array(S * S);
    const keptMask = new Uint8Array(S * S);
    let keptPixels = 0;
    let minX = S,
      maxX = -1,
      minY = S,
      maxY = -1;

    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const idx = y * S + x;
        if (!bin[idx] || visited[idx]) continue;

        let head = 0,
          tail = 0;
        queue[tail++] = idx;
        visited[idx] = 1;

        let cMinX = x,
          cMaxX = x,
          cMinY = y,
          cMaxY = y;
        let touchesBorder = false;
        let inCenter = 0;

        while (head < tail) {
          const cur = queue[head++];
          const cy = (cur / S) | 0;
          const cx = cur - cy * S;
          if (cx < cMinX) cMinX = cx;
          if (cx > cMaxX) cMaxX = cx;
          if (cy < cMinY) cMinY = cy;
          if (cy > cMaxY) cMaxY = cy;
          if (cx <= 2 || cx >= S - 3 || cy <= 2 || cy >= S - 3) touchesBorder = true;
          if (cx >= 10 && cx <= S - 11 && cy >= 10 && cy <= S - 11) inCenter++;

          // 8-connectivity so thin diagonal strokes stay connected
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy;
            if (ny < 0 || ny >= S) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = cx + dx;
              if (nx < 0 || nx >= S) continue;
              const nIdx = ny * S + nx;
              if (bin[nIdx] && !visited[nIdx]) {
                visited[nIdx] = 1;
                queue[tail++] = nIdx;
              }
            }
          }
        }

        const area = tail;
        const cw = cMaxX - cMinX + 1;
        const ch = cMaxY - cMinY + 1;

        // Filter out noise specks and border grid lines
        if (area < 12) continue;
        if (touchesBorder) {
          // If it touches the border and is mostly outside the center, or spans along the border like a grid line, drop it
          if (inCenter < area * 0.25) continue;
          if (cw > S * 0.78 || ch > S * 0.85) continue;
        }
        if (inCenter < 5) continue;

        for (let i = 0; i < tail; i++) {
          keptMask[queue[i]] = 1;
        }
        keptPixels += area;
        if (cMinX < minX) minX = cMinX;
        if (cMaxX > maxX) maxX = cMaxX;
        if (cMinY < minY) minY = cMinY;
        if (cMaxY > maxY) maxY = cMaxY;
      }
    }

    if (keptPixels < 16 || maxX < minX) return null;
    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    if (bh < 11 || bw > S * 0.85) return null;

    // Build soft inverted grayscale crop (dilated mask by 1px to preserve anti-aliased edges)
    const crop = new Float32Array(bw * bh);
    const invDenom = 1 / Math.max(1, p85 - p10);
    for (let y = 0; y < bh; y++) {
      const sy = minY + y;
      for (let x = 0; x < bw; x++) {
        const sx = minX + x;
        let nearKept = keptMask[sy * S + sx];
        if (!nearKept) {
          for (let dy = -1; dy <= 1 && !nearKept; dy++) {
            const ny = sy + dy;
            if (ny < 0 || ny >= S) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = sx + dx;
              if (nx >= 0 && nx < S && keptMask[ny * S + nx]) {
                nearKept = 1;
                break;
              }
            }
          }
        }
        if (nearKept) {
          let v = (p85 - cell[sy * S + sx]) * invDenom;
          if (v < 0) v = 0;
          if (v > 1) v = 1;
          crop[y * bw + x] = v;
        }
      }
    }

    // Resize keeping aspect ratio to fit inside 20x20, centered in 28x28
    const target = 20;
    const scale = target / Math.max(bw, bh);
    const nw = Math.max(1, Math.round(bw * scale));
    const nh = Math.max(1, Math.round(bh * scale));
    const ox = Math.floor((28 - nw) / 2);
    const oy = Math.floor((28 - nh) / 2);

    const out = new Float32Array(28 * 28);
    let maxVal = 0;
    for (let y = 0; y < nh; y++) {
      const srcY = nh > 1 ? (y * (bh - 1)) / (nh - 1) : 0;
      const y0 = Math.floor(srcY);
      const y1 = Math.min(bh - 1, y0 + 1);
      const fy = srcY - y0;
      for (let x = 0; x < nw; x++) {
        const srcX = nw > 1 ? (x * (bw - 1)) / (nw - 1) : 0;
        const x0 = Math.floor(srcX);
        const x1 = Math.min(bw - 1, x0 + 1);
        const fx = srcX - x0;

        const v00 = crop[y0 * bw + x0];
        const v10 = crop[y0 * bw + x1];
        const v01 = crop[y1 * bw + x0];
        const v11 = crop[y1 * bw + x1];
        const top = v00 + (v10 - v00) * fx;
        const bot = v01 + (v11 - v01) * fx;
        const val = top + (bot - top) * fy;
        out[(oy + y) * 28 + (ox + x)] = val;
        if (val > maxVal) maxVal = val;
      }
    }

    if (maxVal > 0.1) {
      for (let i = 0; i < out.length; i++) out[i] /= maxVal;
    }
    return out;
  }

  /* ---------------- Public API ---------------- */

  async function scanPhoto(file) {
    const [model, img] = await Promise.all([loadModel(), loadImageToGray(file)]);
    const warped = findBestGrid(img.gray, img.width, img.height);
    if (!warped) {
      return { ok: false, reason: "no_grid" };
    }

    const grid = Array.from({ length: 9 }, function () {
      return Array(9).fill(0);
    });
    const unsure = Array.from({ length: 9 }, function () {
      return Array(9).fill(false);
    });
    let digitsFound = 0;

    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        const tensor = extractCellTensor(warped, r, c);
        if (!tensor) continue;
        const pred = predictDigit(model, tensor);
        if (pred.digit >= 1 && pred.digit <= 9 && pred.confidence >= 0.35) {
          grid[r][c] = pred.digit;
          unsure[r][c] = pred.confidence < 0.8;
          digitsFound++;
        }
      }
    }

    return { ok: true, grid: grid, unsure: unsure, digitsFound: digitsFound };
  }

  window.SudokuScanner = {
    scanPhoto: scanPhoto,
    preloadModel: loadModel,
  };
})();
