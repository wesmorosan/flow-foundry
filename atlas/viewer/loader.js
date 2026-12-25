// Decodes a scene that is embedded in the page: base64, gzip, then the packed brick format.

window.loadAtlasScene = async function(meta) {
  if (typeof DecompressionStream !== "function")
    throw new Error("This browser cannot unpack the embedded volume.");
  const text = atob(meta.volume);
  const zipped = Uint8Array.from(text, c => c.charCodeAt(0));
  const stream = new Blob([zipped]).stream().pipeThrough(new DecompressionStream("gzip"));
  const bytes = await new Response(stream).arrayBuffer();
  const header = new DataView(bytes);
  if (header.getUint32(0, false) !== 0x42565831) throw new Error("Invalid volume.");
  const dims = [4, 8, 12].map(i => header.getUint32(i, true));
  const count = header.getUint32(16, true);
  const hasProbes = header.getUint32(20, true) === 1;
  const cells = dims.reduce((a, b) => a * Math.ceil(b / 8), 1);
  const bricksOffset = 1048 + cells * 2, probeOffset = bricksOffset + count * 512;
  if (dims.some((n, i) => n !== meta.dims[i]) ||
      bytes.byteLength !== probeOffset + (hasProbes ? cells * 3 : 0))
    throw new Error("Invalid volume length.");
  const matlChunks = Uint8Array.from(atob(meta.materials || ""), c => c.charCodeAt(0));
  return {
    dims,
    lights: meta.lights,
    matlChunks,
    palette: new Uint8Array(bytes, 24, 1024),
    indirection: new Uint16Array(bytes, 1048, cells),
    atlas: new Uint8Array(bytes, bricksOffset, count * 512),
    probes: hasProbes ? new Uint8Array(bytes, probeOffset) : null
  };
};
