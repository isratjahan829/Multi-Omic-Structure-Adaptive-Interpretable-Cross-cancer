/**
 * MOSAIC-GNN forward pass for one patient, in the browser.
 *
 * This is a re-implementation of mosaic/models/mosaic.py and
 * mosaic/models/layers.py, reading the weights the trained checkpoint was
 * exported with. It is not an approximation of the model and it is not a
 * smaller version of it: every layer is computed as the Python model computes
 * it, and scripts/verify.mjs checks the output of this file against the
 * PyTorch model's own output for 48 real held-out patients before the app is
 * allowed to claim anything.
 *
 * Two differences from the published evaluation are real and are reported in
 * the interface rather than hidden:
 *
 *   - the published per-patient numbers average 30 MC-dropout passes; this is
 *     the deterministic forward, with dropout off, which is what a single
 *     prediction should be;
 *   - the published evaluation ran in batches of 64 and let those 64 patients
 *     act as graph anchors for each other, while this predicts one patient
 *     against the 8,762 training anchors alone.
 *
 * The patient graph is where the work is. The Python model builds a dense
 * (1 + 8762)^2 similarity matrix, which is 307 MB and out of the question
 * here, so this file computes the same answer the cheap way: only the new
 * patient's row and the rows of its ten neighbours can affect its own output
 * after two graph layers, and an anchor's row changes only if the new patient
 * displaces one of that anchor's own ten neighbours. That displacement is
 * checked exactly, not assumed away.
 */

export interface TensorMeta {
  name: string;
  shape: number[];
  offset: number;
  size: number;
}

export interface Manifest {
  model: string;
  target: string;
  dims: {
    genes: number;
    node_features: number;
    clinical: number;
    classes: number;
    modules: number;
    gene_hidden: number;
    gene_heads: number;
    gene_layers: number;
    module_hidden: number;
    patient_hidden: number;
    clinical_hidden: number;
    z_shared: number;
    z_specific: number;
    patient_layers: number;
    survival_bins: number;
    relations: number;
    edges: number;
    anchors: number;
    graph_k: number;
    graph_temp: number;
    graph_heads: number;
  };
  heads: {
    class_source: string;
    survival_source: string;
    clinical_residual: boolean;
  };
  names: { genes: string[]; classes: string[]; blocks: string[] };
  module_assign: number[];
  tensors: TensorMeta[];
  examples: Example[];
  fidelity: Record<string, unknown>;
}

export interface Example {
  patient: number;
  cohort: string;
  label: number;
  time_months: number | null;
  event: number;
  expected: {
    logits: number[];
    prob: number[];
    risk: number[] | number;
    hazard: number[];
  };
}

export interface Bundle {
  manifest: Manifest;
  weights: Float32Array;
  anchorsZ: Float32Array;
  anchorIdx: Int32Array;
  anchorSim: Float32Array;
  edgeIndex: Int32Array;
  edgeType: Int32Array;
  edgeWeight: Float32Array;
  examplesX: Float32Array;
  examplesClinical: Float32Array;
}

export interface Prediction {
  logits: Float32Array;
  prob: Float32Array;
  risk: number;
  hazard: Float32Array;
  survival: Float32Array;
  neighbours: { index: number; similarity: number; weight: number }[];
  moduleAttention: Float32Array;
  geneGate: Float32Array;
}

/* ------------------------------------------------------------------ */
/* Small dense ops. Everything is row-major Float32Array.             */
/* ------------------------------------------------------------------ */

/** y = x W^T + b, with W stored (out, in) as PyTorch stores it. */
function linear(
  x: Float32Array,
  w: Float32Array,
  b: Float32Array | null,
  nIn: number,
  nOut: number,
  rows = 1,
  out?: Float32Array,
): Float32Array {
  const y = out ?? new Float32Array(rows * nOut);
  for (let r = 0; r < rows; r++) {
    const xr = r * nIn;
    const yr = r * nOut;
    for (let o = 0; o < nOut; o++) {
      let s = b ? b[o] : 0;
      const wo = o * nIn;
      for (let i = 0; i < nIn; i++) s += x[xr + i] * w[wo + i];
      y[yr + o] = s;
    }
  }
  return y;
}

/** The exact erf-based GELU, which is what torch.nn.GELU computes. */
function gelu(x: Float32Array): Float32Array {
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    x[i] = 0.5 * v * (1 + erf(v / Math.SQRT2));
  }
  return x;
}

/**
 * The error function, to about 1e-16.
 *
 * torch.nn.GELU() computes the exact erf form in double precision. A cheap
 * 1e-7 approximation of erf sounds harmless and is not: the error enters at
 * every activation, and three graph layers over two hundred genes accumulate
 * it into the fourth decimal of a class probability, which is the same order
 * as the tolerance this port is checked against. Cody's rational
 * approximation costs a few more operations and removes the question.
 */
const ERF_A = [3.16112374387056560e0, 1.13864154151050156e2,
  3.77485237685302021e2, 3.20937758913846947e3, 1.85777706184603153e-1];
const ERF_B = [2.36012909523441209e1, 2.44024637934444173e2,
  1.28261652607737228e3, 2.84423683343917062e3];
const ERF_C = [5.64188496988670089e-1, 8.88314979438837594e0,
  6.61191906371416295e1, 2.98635138197400131e2, 8.81952221241769090e2,
  1.71204761263407058e3, 2.05107837782607147e3, 1.23033935479799725e3,
  2.15311535474403846e-8];
const ERF_D = [1.57449261107098347e1, 1.17693950891312499e2,
  5.37181101862009858e2, 1.62138957456669019e3, 3.29079923573345963e3,
  4.36261909014324716e3, 3.43936767414372164e3, 1.23033935480374942e3];
const ERF_P = [3.05326634961232344e-1, 3.60344899949804439e-1,
  1.25781726111229246e-1, 1.60837851487422766e-2, 6.58749161529837803e-4,
  1.63153871373020978e-2];
const ERF_Q = [2.56852019228982242e0, 1.87295284992346047e0,
  5.27905102951428412e-1, 6.05183413124413191e-2, 2.33520497626869185e-3];

function erf(x: number): number {
  const y = Math.abs(x);
  if (y <= 0.46875) {
    const z = y * y;
    let num = ERF_A[4] * z;
    let den = z;
    for (let i = 0; i < 3; i++) {
      num = (num + ERF_A[i]) * z;
      den = (den + ERF_B[i]) * z;
    }
    return (x * (num + ERF_A[3])) / (den + ERF_B[3]);
  }
  let r: number;
  if (y <= 4.0) {
    let num = ERF_C[8] * y;
    let den = y;
    for (let i = 0; i < 7; i++) {
      num = (num + ERF_C[i]) * y;
      den = (den + ERF_D[i]) * y;
    }
    r = (num + ERF_C[7]) / (den + ERF_D[7]);
  } else {
    const z = 1 / (y * y);
    let num = ERF_P[5] * z;
    let den = z;
    for (let i = 0; i < 4; i++) {
      num = (num + ERF_P[i]) * z;
      den = (den + ERF_Q[i]) * z;
    }
    r = (z * (num + ERF_P[4])) / (den + ERF_Q[4]);
    r = (0.5641895835477563 - r) / y;
  }
  const ysq = Math.floor(y * 16) / 16;
  const del = (y - ysq) * (y + ysq);
  r *= Math.exp(-ysq * ysq) * Math.exp(-del);     // now erfc(|x|)
  const e = 1 - r;
  return x < 0 ? -e : e;
}

function layerNorm(
  x: Float32Array,
  g: Float32Array,
  b: Float32Array,
  dim: number,
  rows = 1,
  eps = 1e-5,
): Float32Array {
  for (let r = 0; r < rows; r++) {
    const o = r * dim;
    let mean = 0;
    for (let i = 0; i < dim; i++) mean += x[o + i];
    mean /= dim;
    let v = 0;
    for (let i = 0; i < dim; i++) {
      const d = x[o + i] - mean;
      v += d * d;
    }
    v /= dim;
    const inv = 1 / Math.sqrt(v + eps);
    for (let i = 0; i < dim; i++) x[o + i] = (x[o + i] - mean) * inv * g[i] + b[i];
  }
  return x;
}

function softmaxInPlace(x: Float32Array, from = 0, to = x.length): void {
  let m = -Infinity;
  for (let i = from; i < to; i++) if (x[i] > m) m = x[i];
  let s = 0;
  for (let i = from; i < to; i++) {
    x[i] = Math.exp(x[i] - m);
    s += x[i];
  }
  for (let i = from; i < to; i++) x[i] /= s;
}

/* ------------------------------------------------------------------ */
/* Weight access                                                       */
/* ------------------------------------------------------------------ */

export class Weights {
  private index = new Map<string, TensorMeta>();

  constructor(private buf: Float32Array, metas: TensorMeta[]) {
    for (const m of metas) this.index.set(m.name, m);
  }

  has(name: string): boolean {
    return this.index.has(name);
  }

  get(name: string): Float32Array {
    const m = this.index.get(name);
    if (!m) throw new Error(`the export has no tensor called ${name}`);
    return this.buf.subarray(m.offset, m.offset + m.size);
  }

  shape(name: string): number[] {
    const m = this.index.get(name);
    if (!m) throw new Error(`the export has no tensor called ${name}`);
    return m.shape;
  }
}

/* ------------------------------------------------------------------ */
/* The gene-level encoder                                              */
/* ------------------------------------------------------------------ */

/** Node features (G, F) -> patient vector (patient_hidden,). */
function encodeGenes(
  x: Float32Array,
  w: Weights,
  m: Manifest,
): { z: Float32Array; moduleAttention: Float32Array; geneGate: Float32Array } {
  const { genes: G, node_features: F, gene_hidden: H, gene_heads: HEADS,
          gene_layers: L, relations: R, modules: M, module_hidden: MH,
          patient_hidden: PH } = m.dims;
  const d = H / HEADS;

  // input: Linear -> GELU -> LayerNorm, then + the per-gene embedding
  let h = linear(x, w.get("encoder.input.0.weight"),
                 w.get("encoder.input.0.bias"), F, H, G);
  gelu(h);
  layerNorm(h, w.get("encoder.input.2.weight"),
            w.get("encoder.input.2.bias"), H, G);
  const emb = w.get("encoder.gene_embed");
  for (let i = 0; i < G * H; i++) h[i] += emb[i];

  const src = GLOBAL_EDGES!.src;
  const dst = GLOBAL_EDGES!.dst;
  const etype = GLOBAL_EDGES!.type;
  const logEw = GLOBAL_EDGES!.logWeight;
  const E = src.length;

  for (let l = 0; l < L; l++) {
    const lin = w.get(`encoder.layers.${l}.lin.weight`);      // (H*R, H)
    const attSrc = w.get(`encoder.layers.${l}.att_src`);      // (R, HEADS, d)
    const attDst = w.get(`encoder.layers.${l}.att_dst`);
    const relBias = w.get(`encoder.layers.${l}.rel_bias`);    // (R, HEADS)
    const bias = w.get(`encoder.layers.${l}.bias`);           // (H,)

    // hl[(r, g, head, dd)] laid out as r-major to match the Python permute
    const hl = linear(h, lin, null, H, H * R, G);             // (G, R*H)
    // attention logits per (relation, gene, head)
    const aSrc = new Float32Array(R * G * HEADS);
    const aDst = new Float32Array(R * G * HEADS);
    for (let r = 0; r < R; r++) {
      for (let g = 0; g < G; g++) {
        for (let hd = 0; hd < HEADS; hd++) {
          let s = 0;
          let t = 0;
          const base = g * (R * H) + r * H + hd * d;
          const ab = r * HEADS * d + hd * d;
          for (let k = 0; k < d; k++) {
            s += hl[base + k] * attSrc[ab + k];
            t += hl[base + k] * attDst[ab + k];
          }
          aSrc[(r * G + g) * HEADS + hd] = s;
          aDst[(r * G + g) * HEADS + hd] = t;
        }
      }
    }

    // per-edge logits, then the segment softmax the Python layer uses
    const logit = new Float32Array(E * HEADS);
    let gmax = -Infinity;
    for (let e = 0; e < E; e++) {
      const r = etype[e];
      const s = src[e];
      const t = dst[e];
      for (let hd = 0; hd < HEADS; hd++) {
        let v = aSrc[(r * G + s) * HEADS + hd] + aDst[(r * G + t) * HEADS + hd]
          + relBias[r * HEADS + hd];
        v = v >= 0 ? v : 0.2 * v;                            // leaky_relu(0.2)
        v += logEw[e];
        logit[e * HEADS + hd] = v;
        if (v > gmax) gmax = v;
      }
    }
    const denom = new Float32Array(G * HEADS);
    const expo = new Float32Array(E * HEADS);
    for (let e = 0; e < E; e++) {
      const t = dst[e];
      for (let hd = 0; hd < HEADS; hd++) {
        const v = Math.exp(logit[e * HEADS + hd] - gmax);
        expo[e * HEADS + hd] = v;
        denom[t * HEADS + hd] += v;
      }
    }
    const out = new Float32Array(G * H);
    for (let e = 0; e < E; e++) {
      const r = etype[e];
      const s = src[e];
      const t = dst[e];
      for (let hd = 0; hd < HEADS; hd++) {
        const a = expo[e * HEADS + hd] / (denom[t * HEADS + hd] + 1e-16);
        const mb = s * (R * H) + r * H + hd * d;
        const ob = t * H + hd * d;
        for (let k = 0; k < d; k++) out[ob + k] += hl[mb + k] * a;
      }
    }
    for (let g = 0; g < G; g++) {
      for (let i = 0; i < H; i++) {
        out[g * H + i] += bias[i] + h[g * H + i];            // bias + residual
      }
    }
    layerNorm(out, w.get(`encoder.layers.${l}.norm.weight`),
              w.get(`encoder.layers.${l}.norm.bias`), H, G);
    h = out;
  }

  // ---- module pooling with the within-module gate -------------------- //
  const gateHidden = w.shape("encoder.pool.gate.0.weight")[0];
  const g1 = linear(h, w.get("encoder.pool.gate.0.weight"),
                    w.get("encoder.pool.gate.0.bias"), H, gateHidden, G);
  gelu(g1);
  const score = linear(g1, w.get("encoder.pool.gate.2.weight"),
                       w.get("encoder.pool.gate.2.bias"), gateHidden, 1, G);
  let smax = -Infinity;
  for (let g = 0; g < G; g++) if (score[g] > smax) smax = score[g];
  const member = w.get("encoder.pool.member");               // (G, M)
  const colSum = new Float32Array(M);
  const ex = new Float32Array(G);
  for (let g = 0; g < G; g++) {
    ex[g] = Math.exp(score[g] - smax);
    for (let mm = 0; mm < M; mm++) colSum[mm] += ex[g] * member[g * M + mm];
  }
  const pooled = new Float32Array(M * H);
  const geneGate = new Float32Array(G);
  for (let g = 0; g < G; g++) {
    for (let mm = 0; mm < M; mm++) {
      const me = member[g * M + mm];
      if (me === 0) continue;
      const wgt = (ex[g] * me) / (colSum[mm] + 1e-12);
      geneGate[g] += wgt;
      const hb = g * H;
      const pb = mm * H;
      for (let i = 0; i < H; i++) pooled[pb + i] += wgt * h[hb + i];
    }
  }
  const proj = linear(pooled, w.get("encoder.pool.proj.0.weight"),
                      w.get("encoder.pool.proj.0.bias"), H, MH, M);
  gelu(proj);
  layerNorm(proj, w.get("encoder.pool.proj.3.weight"),
            w.get("encoder.pool.proj.3.bias"), MH, M);

  // ---- attention over modules ---------------------------------------- //
  const key = linear(proj, w.get("encoder.readout.key.weight"),
                     w.get("encoder.readout.key.bias"), MH, MH, M);
  const query = w.get("encoder.readout.query");
  const attn = new Float32Array(M);
  const scale = 1 / Math.sqrt(MH);
  for (let mm = 0; mm < M; mm++) {
    let s = 0;
    for (let i = 0; i < MH; i++) s += key[mm * MH + i] * query[i];
    attn[mm] = s * scale;
  }
  softmaxInPlace(attn);
  const value = linear(proj, w.get("encoder.readout.value.weight"),
                       w.get("encoder.readout.value.bias"), MH, MH, M);
  const pooledZ = new Float32Array(MH);
  for (let mm = 0; mm < M; mm++) {
    const a = attn[mm];
    for (let i = 0; i < MH; i++) pooledZ[i] += a * value[mm * MH + i];
  }
  const z = linear(pooledZ, w.get("encoder.readout.out.0.weight"),
                   w.get("encoder.readout.out.0.bias"), MH, PH, 1);
  gelu(z);
  layerNorm(z, w.get("encoder.readout.out.3.weight"),
            w.get("encoder.readout.out.3.bias"), PH, 1);
  return { z, moduleAttention: attn, geneGate };
}

/** The gene graph, held once because it never changes between patients. */
let GLOBAL_EDGES: {
  src: Int32Array;
  dst: Int32Array;
  type: Int32Array;
  logWeight: Float32Array;
} | null = null;

export function setGraph(
  edgeIndex: Int32Array,
  edgeType: Int32Array,
  edgeWeight: Float32Array,
): void {
  const E = edgeType.length;
  const logWeight = new Float32Array(E);
  for (let e = 0; e < E; e++) {
    logWeight[e] = Math.log(Math.max(edgeWeight[e], 1e-6));
  }
  GLOBAL_EDGES = {
    src: edgeIndex.subarray(0, E) as Int32Array,
    dst: edgeIndex.subarray(E, 2 * E) as Int32Array,
    type: edgeType,
    logWeight,
  };
}

/* ------------------------------------------------------------------ */
/* The learned patient graph, computed the cheap exact way             */
/* ------------------------------------------------------------------ */

let ANCHOR_UNITS: Float32Array | null = null; // (heads, A, D), L2-normalised

function anchorUnits(b: Bundle, w: Weights): Float32Array {
  if (ANCHOR_UNITS) return ANCHOR_UNITS;
  const { anchors: A, graph_heads: HD } = b.manifest.dims;
  const D = b.manifest.dims.z_shared + b.manifest.dims.z_specific;
  const metric = w.get("graph_learner.metric");
  const u = new Float32Array(HD * A * D);
  for (let h = 0; h < HD; h++) {
    for (let a = 0; a < A; a++) {
      const o = (h * A + a) * D;
      const zo = a * D;
      let n = 0;
      for (let i = 0; i < D; i++) {
        const v = b.anchorsZ[zo + i] * metric[h * D + i];
        u[o + i] = v;
        n += v * v;
      }
      const inv = 1 / Math.max(Math.sqrt(n), 1e-12);
      for (let i = 0; i < D; i++) u[o + i] *= inv;
    }
  }
  ANCHOR_UNITS = u;
  return u;
}

/** Similarity of one patient to every anchor, already divided by temp. */
function similarities(z: Float32Array, b: Bundle, w: Weights): Float32Array {
  const { anchors: A, graph_heads: HD, graph_temp: TEMP } = b.manifest.dims;
  const D = b.manifest.dims.z_shared + b.manifest.dims.z_specific;
  const metric = w.get("graph_learner.metric");
  const u = anchorUnits(b, w);
  const un = new Float32Array(HD * D);
  for (let h = 0; h < HD; h++) {
    let n = 0;
    for (let i = 0; i < D; i++) {
      const v = z[i] * metric[h * D + i];
      un[h * D + i] = v;
      n += v * v;
    }
    const inv = 1 / Math.max(Math.sqrt(n), 1e-12);
    for (let i = 0; i < D; i++) un[h * D + i] *= inv;
  }
  const sim = new Float32Array(A);
  for (let h = 0; h < HD; h++) {
    const ub = h * A * D;
    for (let a = 0; a < A; a++) {
      let s = 0;
      const o = ub + a * D;
      for (let i = 0; i < D; i++) s += un[h * D + i] * u[o + i];
      sim[a] += s;
    }
  }
  for (let a = 0; a < A; a++) sim[a] = sim[a] / HD / TEMP;
  return sim;
}

/** The k largest entries of `sim`, largest first. */
function topK(sim: Float32Array, k: number): { idx: Int32Array; val: Float32Array } {
  const idx = new Int32Array(k);
  const val = new Float32Array(k).fill(-Infinity);
  for (let a = 0; a < sim.length; a++) {
    const v = sim[a];
    if (v <= val[k - 1]) continue;
    let p = k - 1;
    while (p > 0 && val[p - 1] < v) {
      val[p] = val[p - 1];
      idx[p] = idx[p - 1];
      p--;
    }
    val[p] = v;
    idx[p] = a;
  }
  return { idx, val };
}

/**
 * One GCN block: norm(h + GELU(Linear(agg))).
 * `agg` is the already-aggregated adjacency row times the layer's inputs.
 */
function gcnBlock(
  h: Float32Array,
  agg: Float32Array,
  w: Weights,
  layer: number,
  D: number,
): Float32Array {
  const t = linear(agg, w.get(`patient_gnn.blocks.${layer}.0.weight`),
                   w.get(`patient_gnn.blocks.${layer}.0.bias`), D, D, 1);
  gelu(t);
  for (let i = 0; i < D; i++) t[i] += h[i];
  layerNorm(t, w.get(`patient_gnn.norms.${layer}.weight`),
            w.get(`patient_gnn.norms.${layer}.bias`), D, 1);
  return t;
}

/**
 * Run the two patient-graph layers for one new patient.
 *
 * Exactly what the dense implementation computes, without the dense matrix.
 * After two layers only the patient's own row and the rows of its k
 * neighbours can reach its output, and a neighbour's row differs from the
 * stored anchors-only row only if this patient displaces one of that
 * neighbour's own k neighbours. That case is handled rather than ignored.
 */
function patientGraph(
  z: Float32Array,
  b: Bundle,
  w: Weights,
): { z: Float32Array; neighbours: Prediction["neighbours"] } {
  const { graph_k: K } = b.manifest.dims;
  const D = b.manifest.dims.z_shared + b.manifest.dims.z_specific;
  const A = b.manifest.dims.anchors;
  const sim = similarities(z, b, w);
  const { idx: nIdx, val: nVal } = topK(sim, K);

  // row 0: softmax over the chosen k, then the self-loop and row normalising
  const rowW = new Float32Array(K);
  for (let j = 0; j < K; j++) rowW[j] = nVal[j];
  softmaxInPlace(rowW);
  for (let j = 0; j < K; j++) rowW[j] *= 0.5;                 // the self-loop
  const selfW = 0.5;

  // layer 0 aggregation for the new patient
  const agg0 = new Float32Array(D);
  for (let i = 0; i < D; i++) agg0[i] = selfW * z[i];
  for (let j = 0; j < K; j++) {
    const o = nIdx[j] * D;
    const g = rowW[j];
    for (let i = 0; i < D; i++) agg0[i] += g * b.anchorsZ[o + i];
  }
  const h1self = gcnBlock(z, agg0, w, 0, D);

  // layer 0 for each neighbour, whose row may now include this patient
  const h1n: Float32Array[] = [];
  const cand = new Float32Array(K + 1);
  for (let j = 0; j < K; j++) {
    const a = nIdx[j];
    const base = a * K;
    const simToNew = sim[a];
    let count = K;
    const ids = new Int32Array(K);
    const vals = new Float32Array(K);
    for (let t = 0; t < K; t++) {
      ids[t] = b.anchorIdx[base + t];
      vals[t] = b.anchorSim[base + t];
    }
    let includesNew = false;
    if (simToNew > vals[K - 1]) {
      // the new patient enters this anchor's neighbourhood, displacing the
      // weakest of its stored neighbours
      includesNew = true;
      let p = K - 1;
      while (p > 0 && vals[p - 1] < simToNew) {
        vals[p] = vals[p - 1];
        ids[p] = ids[p - 1];
        p--;
      }
      vals[p] = simToNew;
      ids[p] = -1;                                           // -1 is "this patient"
    }
    for (let t = 0; t < count; t++) cand[t] = vals[t];
    softmaxInPlace(cand, 0, count);
    const agg = new Float32Array(D);
    const ao = a * D;
    for (let i = 0; i < D; i++) agg[i] = 0.5 * b.anchorsZ[ao + i];
    for (let t = 0; t < count; t++) {
      const g = cand[t] * 0.5;
      if (ids[t] === -1) {
        for (let i = 0; i < D; i++) agg[i] += g * z[i];
      } else {
        const o = ids[t] * D;
        for (let i = 0; i < D; i++) agg[i] += g * b.anchorsZ[o + i];
      }
    }
    const hAnchor = b.anchorsZ.subarray(ao, ao + D);
    h1n.push(gcnBlock(hAnchor as Float32Array, agg, w, 0, D));
    void includesNew;
    void A;
  }

  // layer 1 for the new patient, over the neighbours' updated embeddings
  const agg1 = new Float32Array(D);
  for (let i = 0; i < D; i++) agg1[i] = selfW * h1self[i];
  for (let j = 0; j < K; j++) {
    const g = rowW[j];
    const hv = h1n[j];
    for (let i = 0; i < D; i++) agg1[i] += g * hv[i];
  }
  const out = gcnBlock(h1self, agg1, w, 1, D);

  const neighbours = [] as Prediction["neighbours"];
  for (let j = 0; j < K; j++) {
    neighbours.push({ index: nIdx[j], similarity: nVal[j], weight: rowW[j] * 2 });
  }
  return { z: out, neighbours };
}

/* ------------------------------------------------------------------ */
/* The whole forward                                                   */
/* ------------------------------------------------------------------ */

function head(
  z: Float32Array,
  w: Weights,
  prefix: string,
  nIn: number,
  hidden: number,
  nOut: number,
): Float32Array {
  const t = linear(z, w.get(`${prefix}.0.weight`), w.get(`${prefix}.0.bias`),
                   nIn, hidden, 1);
  gelu(t);
  return linear(t, w.get(`${prefix}.3.weight`), w.get(`${prefix}.3.bias`),
                hidden, nOut, 1);
}

/**
 * Predict for one patient.
 *
 * `x` is the (genes x node_features) tensor in the model's own standardised
 * units and `clinical` the standardised clinical vector; both are what the
 * exported example patients carry, and what the sliders in the interface
 * change.
 */
export function predict(
  x: Float32Array,
  clinical: Float32Array,
  b: Bundle,
  w: Weights,
): Prediction {
  const m = b.manifest;
  const { patient_hidden: PH, clinical_hidden: CH, clinical: C,
          z_shared: ZS, z_specific: ZSP, classes: NC,
          survival_bins: NB } = m.dims;
  const D = ZS + ZSP;

  const enc = encodeGenes(x, w, m);
  let fused: Float32Array;
  if (w.has("clinical.0.weight")) {
    const c = linear(clinical, w.get("clinical.0.weight"),
                     w.get("clinical.0.bias"), C, CH, 1);
    gelu(c);
    layerNorm(c, w.get("clinical.3.weight"), w.get("clinical.3.bias"), CH, 1);
    fused = new Float32Array(PH + CH);
    fused.set(enc.z, 0);
    fused.set(c, PH);
  } else {
    fused = enc.z;
  }
  const f1 = linear(fused, w.get("fuse.0.weight"), w.get("fuse.0.bias"),
                    fused.length, PH, 1);
  gelu(f1);
  const z0 = linear(f1, w.get("fuse.3.weight"), w.get("fuse.3.bias"),
                    PH, D, 1);

  const { z, neighbours } = patientGraph(z0, b, w);

  // The heads read a slice of the latent; which slice is a property of the
  // trained model and travels in the manifest rather than being assumed.
  const slice = (src: string): Float32Array =>
    src === "specific" ? z.subarray(ZS, D) as Float32Array
      : src === "full" ? z
      : z.subarray(0, ZS) as Float32Array;

  const clsIn = slice(m.heads.class_source);
  const survIn = slice(m.heads.survival_source);
  const logits = head(clsIn, w, "cls_head", clsIn.length, PH, NC);
  const risk = head(survIn, w, "risk_head", survIn.length, PH, 1);
  const hazard = head(survIn, w, "hazard_head", survIn.length, PH, NB);

  if (m.heads.clinical_residual && w.has("res_cls.weight")) {
    const rc = linear(clinical, w.get("res_cls.weight"), null, C, NC, 1);
    for (let i = 0; i < NC; i++) logits[i] += rc[i];
    const rr = linear(clinical, w.get("res_risk.weight"), null, C, 1, 1);
    risk[0] += rr[0];
    const rh = linear(clinical, w.get("res_hazard.weight"), null, C, NB, 1);
    for (let i = 0; i < NB; i++) hazard[i] += rh[i];
  }

  const prob = new Float32Array(logits);
  softmaxInPlace(prob);
  const hz = new Float32Array(NB);
  const survival = new Float32Array(NB);
  let s = 1;
  for (let i = 0; i < NB; i++) {
    hz[i] = 1 / (1 + Math.exp(-hazard[i]));
    s *= 1 - hz[i];
    survival[i] = s;
  }
  return {
    logits,
    prob,
    risk: risk[0],
    hazard: hz,
    survival,
    neighbours,
    moduleAttention: enc.moduleAttention,
    geneGate: enc.geneGate,
  };
}

/** Forget the cached anchor projections, e.g. after loading a new bundle. */
export function resetCaches(): void {
  ANCHOR_UNITS = null;
}
