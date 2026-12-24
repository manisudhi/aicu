import * as THREE from "three";

export interface SamplePoint {
  x: number;
  z: number;
  ux: number;
  uz: number;
  lx: number;
  lz: number;
  arc: number;
}

export function cleanPolylineXZ(points: [number, number][]): Array<{ x: number; z: number }> {
  const out: Array<{ x: number; z: number }> = [];
  for (const [sx, sy] of points) {
    const x = sx;
    const z = -sy;
    if (out.length === 0) {
      out.push({ x, z });
      continue;
    }
    const prev = out[out.length - 1];
    if (Math.hypot(x - prev.x, z - prev.z) > 0.08) {
      out.push({ x, z });
    }
  }
  return out;
}

/** Sample a polyline at any arc distance `s` (in meters). */
export function samplePolyline(pts: Array<{ x: number; z: number }>): {
  totalLength: number;
  at: (s: number) => SamplePoint;
} {
  const cum: number[] = [0];
  for (let i = 0; i < pts.length - 1; i++) {
    cum.push(cum[i] + Math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].z - pts[i].z));
  }
  const totalLength = cum[cum.length - 1];

  const at = (sRaw: number): SamplePoint => {
    const s = Math.max(0, Math.min(totalLength, sRaw));
    let seg = 0;
    while (seg < pts.length - 2 && cum[seg + 1] < s) {
      seg++;
    }
    const a = pts[seg];
    const b = pts[seg + 1];
    const segLen = Math.max(1e-5, cum[seg + 1] - cum[seg]);
    const t = Math.max(0, Math.min(1, (s - cum[seg]) / segLen));
    const dx = b.x - a.x;
    const dz = b.z - a.z;
    const ux = dx / segLen;
    const uz = dz / segLen;
    return {
      x: a.x + dx * t,
      z: a.z + dz * t,
      ux,
      uz,
      lx: uz,
      lz: -ux,
      arc: s,
    };
  };

  return { totalLength, at };
}

/**
 * Build a mitred ribbon along a SUMO [x, y][] polyline with world-space/arc UVs
 * and optional tyre-track vertex color shading for asphalt.
 */
export function buildMitredRibbon(
  points: [number, number][],
  width: number,
  y: number,
  options?: {
    offsetLeft?: number;
    uScale?: number;
    vScale?: number;
    tyreTrackShading?: boolean;
    baseColorHex?: number;
    seedOffset?: number;
  }
): THREE.BufferGeometry | null {
  const pts = cleanPolylineXZ(points);
  if (pts.length < 2) return null;

  const offsetLeft = options?.offsetLeft ?? 0;
  const uScale = options?.uScale ?? 1.0;
  const vScale = options?.vScale ?? 1.0 / 12.0;
  const tyreShading = options?.tyreTrackShading ?? false;
  const halfW = width * 0.5;

  // Compute segment unit directions & left normals
  const segDirs: Array<{ ux: number; uz: number; lx: number; lz: number; len: number }> = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const dx = pts[i + 1].x - pts[i].x;
    const dz = pts[i + 1].z - pts[i].z;
    const len = Math.hypot(dx, dz);
    const ux = dx / Math.max(1e-5, len);
    const uz = dz / Math.max(1e-5, len);
    segDirs.push({ ux, uz, lx: uz, lz: -ux, len });
  }

  // Mitred vertex pairs (left & right) at every polyline vertex
  const leftVerts: Array<{ x: number; z: number; arc: number }> = [];
  const rightVerts: Array<{ x: number; z: number; arc: number }> = [];
  const centerVerts: Array<{ x: number; z: number; arc: number }> = [];
  let arc = 0;

  for (let i = 0; i < pts.length; i++) {
    if (i > 0) arc += segDirs[i - 1].len;
    let mx: number;
    let mz: number;
    let miterScale = 1.0;

    if (i === 0) {
      mx = segDirs[0].lx;
      mz = segDirs[0].lz;
    } else if (i === pts.length - 1) {
      mx = segDirs[segDirs.length - 1].lx;
      mz = segDirs[segDirs.length - 1].lz;
    } else {
      const n0 = segDirs[i - 1];
      const n1 = segDirs[i];
      const sx = n0.lx + n1.lx;
      const sz = n0.lz + n1.lz;
      const sLen = Math.hypot(sx, sz);
      if (sLen < 1e-4) {
        mx = n0.lx;
        mz = n0.lz;
      } else {
        mx = sx / sLen;
        mz = sz / sLen;
        const denom = mx * n0.lx + mz * n0.lz;
        miterScale = Math.min(2.1, 1.0 / Math.max(0.45, denom));
      }
    }

    const lDist = (offsetLeft + halfW) * miterScale;
    const cDist = offsetLeft * miterScale;
    const rDist = (offsetLeft - halfW) * miterScale;
    leftVerts.push({ x: pts[i].x + mx * lDist, z: pts[i].z + mz * lDist, arc });
    centerVerts.push({ x: pts[i].x + mx * cDist, z: pts[i].z + mz * cDist, arc });
    rightVerts.push({ x: pts[i].x + mx * rDist, z: pts[i].z + mz * rDist, arc });
  }

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const colors: number[] = [];
  const baseCol = new THREE.Color(options?.baseColorHex ?? 0xffffff);
  const seedOff = options?.seedOffset ?? 0;

  const pushTri = (
    ax: number, az: number, au: number, av: number, ac: number,
    bx: number, bz: number, bu: number, bv: number, bc: number,
    cx: number, cz: number, cu: number, cv: number, cc: number
  ) => {
    positions.push(ax, y, az, bx, y, bz, cx, y, cz);
    normals.push(0, 1, 0, 0, 1, 0, 0, 1, 0);
    uvs.push(au, av, bu, bv, cu, cv);
    colors.push(
      baseCol.r * ac, baseCol.g * ac, baseCol.b * ac,
      baseCol.r * bc, baseCol.g * bc, baseCol.b * bc,
      baseCol.r * cc, baseCol.g * cc, baseCol.b * cc
    );
  };

  for (let i = 0; i < pts.length - 1; i++) {
    const l0 = leftVerts[i];
    const l1 = leftVerts[i + 1];
    const r0 = rightVerts[i];
    const r1 = rightVerts[i + 1];
    const v0 = l0.arc * vScale;
    const v1 = l1.arc * vScale;

    if (tyreShading) {
      // Split longitudinally through center so tyre tracks / edge wear render along each lane
      const c0 = centerVerts[i];
      const c1 = centerVerts[i + 1];
      const w0 = 0.88 + 0.08 * Math.sin((l0.arc + seedOff) * 0.13);
      const w1 = 0.88 + 0.08 * Math.sin((l1.arc + seedOff) * 0.13);
      const edgeBright = 1.03;
      const trackDark = 0.80;

      // Left half (l -> c)
      pushTri(
        l0.x, l0.z, 0, v0, edgeBright,
        c0.x, c0.z, 0.5 * uScale, v0, trackDark * w0,
        l1.x, l1.z, 0, v1, edgeBright
      );
      pushTri(
        c0.x, c0.z, 0.5 * uScale, v0, trackDark * w0,
        c1.x, c1.z, 0.5 * uScale, v1, trackDark * w1,
        l1.x, l1.z, 0, v1, edgeBright
      );
      // Right half (c -> r)
      pushTri(
        c0.x, c0.z, 0.5 * uScale, v0, trackDark * w0,
        r0.x, r0.z, 1.0 * uScale, v0, edgeBright,
        c1.x, c1.z, 0.5 * uScale, v1, trackDark * w1
      );
      pushTri(
        r0.x, r0.z, 1.0 * uScale, v0, edgeBright,
        r1.x, r1.z, 1.0 * uScale, v1, edgeBright,
        c1.x, c1.z, 0.5 * uScale, v1, trackDark * w1
      );
    } else {
      pushTri(
        l0.x, l0.z, 0, v0, 1.0,
        r0.x, r0.z, uScale, v0, 1.0,
        l1.x, l1.z, 0, v1, 1.0
      );
      pushTri(
        r0.x, r0.z, uScale, v0, 1.0,
        r1.x, r1.z, uScale, v1, 1.0,
        l1.x, l1.z, 0, v1, 1.0
      );
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geom.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  if (tyreShading || options?.baseColorHex !== undefined) {
    geom.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  }
  return geom;
}

/** Emit oriented arc-following quads (e.g. dashed white dividers) along a polyline. */
export function buildArcDashedQuads(
  points: [number, number][],
  offsetLeft: number,
  dashLen: number,
  gapLen: number,
  width: number,
  y: number,
  startMargin = 4.0,
  endMargin = 6.0
): THREE.BufferGeometry | null {
  const pts = cleanPolylineXZ(points);
  if (pts.length < 2) return null;
  const sampler = samplePolyline(pts);
  if (sampler.totalLength <= startMargin + endMargin + dashLen) return null;

  const positions: number[] = [];
  const normals: number[] = [];
  const halfW = width * 0.5;

  for (let s = startMargin; s < sampler.totalLength - endMargin - 0.5; s += dashLen + gapLen) {
    const sEnd = Math.min(s + dashLen, sampler.totalLength - endMargin);
    if (sEnd - s < 0.6) break;
    const p0 = sampler.at(s);
    const p1 = sampler.at(sEnd);
    const c0x = p0.x + p0.lx * offsetLeft;
    const c0z = p0.z + p0.lz * offsetLeft;
    const c1x = p1.x + p1.lx * offsetLeft;
    const c1z = p1.z + p1.lz * offsetLeft;

    const l0x = c0x + p0.lx * halfW;
    const l0z = c0z + p0.lz * halfW;
    const r0x = c0x - p0.lx * halfW;
    const r0z = c0z - p0.lz * halfW;
    const l1x = c1x + p1.lx * halfW;
    const l1z = c1z + p1.lz * halfW;
    const r1x = c1x - p1.lx * halfW;
    const r1z = c1z - p1.lz * halfW;

    positions.push(
      l0x, y, l0z,
      r0x, y, r0z,
      l1x, y, l1z,
      r0x, y, r0z,
      r1x, y, r1z,
      l1x, y, l1z
    );
    for (let k = 0; k < 6; k++) normals.push(0, 1, 0);
  }

  if (positions.length === 0) return null;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  return geom;
}

/** Build alternating painted 3D kerb blocks along a polyline at lateral offsetLeft. */
export function buildStripedKerb3D(
  points: [number, number][],
  offsetLeft: number,
  kerbWidth: number,
  kerbHeight: number,
  segLen: number,
  colorA: number,
  colorB: number,
  startMargin = 1.0,
  endMargin = 1.0
): THREE.BufferGeometry | null {
  const pts = cleanPolylineXZ(points);
  if (pts.length < 2) return null;
  const sampler = samplePolyline(pts);
  if (sampler.totalLength <= startMargin + endMargin + 1.0) return null;

  const positions: number[] = [];
  const normals: number[] = [];
  const colors: number[] = [];
  const colA = new THREE.Color(colorA);
  const colB = new THREE.Color(colorB);
  const halfW = kerbWidth * 0.5;
  let stepIdx = 0;

  const pushFace = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
    dx: number, dy: number, dz: number,
    nx: number, ny: number, nz: number,
    col: THREE.Color
  ) => {
    positions.push(
      ax, ay, az, bx, by, bz, cx, cy, cz,
      bx, by, bz, dx, dy, dz, cx, cy, cz
    );
    for (let i = 0; i < 6; i++) {
      normals.push(nx, ny, nz);
      colors.push(col.r, col.g, col.b);
    }
  };

  for (let s = startMargin; s < sampler.totalLength - endMargin - 0.3; s += segLen) {
    const sEnd = Math.min(s + segLen, sampler.totalLength - endMargin);
    if (sEnd - s < 0.35) break;
    const p0 = sampler.at(s);
    const p1 = sampler.at(sEnd);
    const col = stepIdx % 2 === 0 ? colA : colB;
    stepIdx++;

    const c0x = p0.x + p0.lx * offsetLeft;
    const c0z = p0.z + p0.lz * offsetLeft;
    const c1x = p1.x + p1.lx * offsetLeft;
    const c1z = p1.z + p1.lz * offsetLeft;

    const l0x = c0x + p0.lx * halfW;
    const l0z = c0z + p0.lz * halfW;
    const r0x = c0x - p0.lx * halfW;
    const r0z = c0z - p0.lz * halfW;
    const l1x = c1x + p1.lx * halfW;
    const l1z = c1z + p1.lz * halfW;
    const r1x = c1x - p1.lx * halfW;
    const r1z = c1z - p1.lz * halfW;

    // Top face
    pushFace(
      l0x, kerbHeight, l0z, r0x, kerbHeight, r0z,
      l1x, kerbHeight, l1z, r1x, kerbHeight, r1z,
      0, 1, 0, col
    );
    // Left side wall (facing +left)
    pushFace(
      l1x, kerbHeight, l1z, l0x, kerbHeight, l0z,
      l1x, 0, l1z, l0x, 0, l0z,
      p0.lx, 0, p0.lz, col
    );
    // Right side wall (facing -left)
    pushFace(
      r0x, kerbHeight, r0z, r1x, kerbHeight, r1z,
      r0x, 0, r0z, r1x, 0, r1z,
      -p0.lx, 0, -p0.lz, col
    );
  }

  if (positions.length === 0) return null;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geom.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  return geom;
}

export interface PbrMaterialMaps {
  map: THREE.Texture;
  normalMap: THREE.Texture;
  roughnessMap: THREE.Texture;
}

export function loadPbrMaps(
  dirUrl: string,
  repeatX: number,
  repeatY: number,
  maxAnisotropy: number,
  track: <T extends { dispose: () => void }>(obj: T) => T
): PbrMaterialMaps {
  const loader = new THREE.TextureLoader();
  const setup = (file: string, isColor: boolean): THREE.Texture => {
    const tex = track(loader.load(`${dirUrl}/${file}`));
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeatX, repeatY);
    tex.anisotropy = Math.min(8, Math.max(1, maxAnisotropy));
    tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    return tex;
  };
  return {
    map: setup("color.jpg", true),
    normalMap: setup("normal.jpg", false),
    roughnessMap: setup("roughness.jpg", false),
  };
}
