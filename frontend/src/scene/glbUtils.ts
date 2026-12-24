import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";

export interface ExtractedMeshPart {
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
}

const sharedLoader = new GLTFLoader();
const inflightCache = new Map<string, Promise<GLTF>>();

export function loadGlbCached(url: string): Promise<GLTF> {
  let p = inflightCache.get(url);
  if (!p) {
    p = new Promise<GLTF>((resolve, reject) => {
      sharedLoader.load(
        url,
        (gltf) => resolve(gltf),
        undefined,
        (err) => reject(err)
      );
    });
    inflightCache.set(url, p);
  }
  return p;
}

export function extractNormalizedParts(
  gltfScene: THREE.Object3D,
  options: {
    targetSize?: [number, number, number];
    targetHeight?: number;
    rotYOffset?: number;
    doubleSided?: boolean;
  }
): ExtractedMeshPart[] {
  gltfScene.updateMatrixWorld(true);
  const rotY = options.rotYOffset ?? 0;
  const preRot = new THREE.Matrix4().makeRotationY(rotY);

  const rawParts: Array<{ geom: THREE.BufferGeometry; mat: THREE.Material }> = [];
  const fullBox = new THREE.Box3();
  const tmpBox = new THREE.Box3();

  gltfScene.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    const g = mesh.geometry.clone();
    g.applyMatrix4(mesh.matrixWorld);
    if (rotY !== 0) g.applyMatrix4(preRot);
    g.computeBoundingBox();
    if (g.boundingBox) {
      tmpBox.copy(g.boundingBox);
      fullBox.union(tmpBox);
    }
    const matRaw = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const mat = matRaw ? matRaw.clone() : new THREE.MeshStandardMaterial({ color: 0xcccccc });
    if (options.doubleSided) {
      mat.side = THREE.DoubleSide;
    }
    rawParts.push({ geom: g, mat });
  });

  if (rawParts.length === 0 || fullBox.isEmpty()) return [];

  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  fullBox.getSize(size);
  fullBox.getCenter(center);

  let sx = 1.0;
  let sy = 1.0;
  let sz = 1.0;
  if (options.targetSize) {
    const [tw, th, tl] = options.targetSize;
    sx = tw / Math.max(1e-4, size.x);
    sy = th / Math.max(1e-4, size.y);
    sz = tl / Math.max(1e-4, size.z);
  } else if (options.targetHeight) {
    const uni = options.targetHeight / Math.max(1e-4, size.y);
    sx = sy = sz = uni;
  }

  const normMat = new THREE.Matrix4()
    .makeScale(sx, sy, sz)
    .multiply(new THREE.Matrix4().makeTranslation(-center.x, -fullBox.min.y, -center.z));

  const out: ExtractedMeshPart[] = [];
  for (const part of rawParts) {
    part.geom.applyMatrix4(normMat);
    part.geom.computeBoundingBox();
    part.geom.computeBoundingSphere();
    out.push({ geometry: part.geom, material: part.mat });
  }
  return out;
}

export function buildInstancedAsset(
  parts: ExtractedMeshPart[],
  transforms: Array<{ x: number; y: number; z: number; rotY: number; scale?: number; tint?: number }>,
  options?: { castShadow?: boolean; receiveShadow?: boolean }
): { group: THREE.Group; dispose: () => void } {
  const group = new THREE.Group();
  const disposables: Array<{ dispose: () => void }> = [];
  if (transforms.length === 0 || parts.length === 0) {
    return { group, dispose: () => {} };
  }

  const dummy = new THREE.Object3D();
  const tmpColor = new THREE.Color();
  const hasTint = transforms.some((t) => t.tint !== undefined);

  for (const part of parts) {
    disposables.push(part.geometry, part.material);
    const im = new THREE.InstancedMesh(part.geometry, part.material, transforms.length);
    im.castShadow = options?.castShadow ?? true;
    im.receiveShadow = options?.receiveShadow ?? true;
    for (let i = 0; i < transforms.length; i++) {
      const t = transforms[i];
      const sc = t.scale ?? 1.0;
      dummy.position.set(t.x, t.y, t.z);
      dummy.rotation.set(0, t.rotY, 0);
      dummy.scale.set(sc, sc, sc);
      dummy.updateMatrix();
      im.setMatrixAt(i, dummy.matrix);
      if (hasTint) {
        tmpColor.setHex(t.tint ?? 0xffffff);
        im.setColorAt(i, tmpColor);
      }
    }
    im.instanceMatrix.needsUpdate = true;
    if (im.instanceColor) im.instanceColor.needsUpdate = true;
    im.computeBoundingSphere();
    group.add(im);
  }

  return {
    group,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}
