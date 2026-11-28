import type { Bundle, Manifest } from "./mosaic";
import { Weights, setGraph, resetCaches } from "./mosaic";

/**
 * Fetch the exported model. Everything is a plain file under public/model,
 * so this works on any static host and needs no server of its own.
 */
export async function loadBundle(
  base = "model",
  onProgress?: (label: string) => void,
): Promise<{ bundle: Bundle; weights: Weights }> {
  const get = async (name: string) => {
    onProgress?.(name);
    const r = await fetch(`${base}/${name}`);
    if (!r.ok) throw new Error(`could not fetch ${name}: ${r.status}`);
    return r.arrayBuffer();
  };

  onProgress?.("manifest.json");
  const mr = await fetch(`${base}/manifest.json`);
  if (!mr.ok) throw new Error(`could not fetch the manifest: ${mr.status}`);
  const manifest = (await mr.json()) as Manifest;

  const [weightsBuf, anchorsBuf, aIdxBuf, aSimBuf, eiBuf, etBuf, ewBuf,
         exBuf, ecBuf] = await Promise.all([
    get("weights.bin"), get("anchors_z.bin"), get("anchor_topk_idx.bin"),
    get("anchor_topk_sim.bin"), get("edge_index.bin"), get("edge_type.bin"),
    get("edge_weight.bin"), get("examples_x.bin"),
    get("examples_clinical.bin"),
  ]);

  const bundle: Bundle = {
    manifest,
    weights: new Float32Array(weightsBuf),
    anchorsZ: new Float32Array(anchorsBuf),
    anchorIdx: new Int32Array(aIdxBuf),
    anchorSim: new Float32Array(aSimBuf),
    edgeIndex: new Int32Array(eiBuf),
    edgeType: new Int32Array(etBuf),
    edgeWeight: new Float32Array(ewBuf),
    examplesX: new Float32Array(exBuf),
    examplesClinical: new Float32Array(ecBuf),
  };
  const weights = new Weights(bundle.weights, manifest.tensors);
  setGraph(bundle.edgeIndex, bundle.edgeType, bundle.edgeWeight);
  resetCaches();
  return { bundle, weights };
}

export function totalBytes(b: Bundle): number {
  return (
    b.weights.byteLength + b.anchorsZ.byteLength + b.anchorIdx.byteLength +
    b.anchorSim.byteLength + b.edgeIndex.byteLength + b.edgeType.byteLength +
    b.edgeWeight.byteLength + b.examplesX.byteLength +
    b.examplesClinical.byteLength
  );
}
