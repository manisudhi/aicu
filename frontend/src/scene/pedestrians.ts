import * as THREE from "three";
import type { PedestrianState } from "../types";

interface PedFrame {
  simTime: number;
  peds: Map<string, PedestrianState>;
}

const MAX_PEDESTRIANS = 1024;
const CLOTHING_PALETTE = [
  0x2563eb, 0xdc2626, 0x059669, 0xd97706, 0x7c3aed, 0x0891b2, 0xe11d48, 0x4f46e5,
  0xf59e0b, 0x0d9488, 0xea580c, 0x475569,
];

function lerpAngleRad(a: number, b: number, t: number): number {
  let diff = ((b - a + Math.PI) % (2 * Math.PI)) - Math.PI;
  if (diff < -Math.PI) diff += 2 * Math.PI;
  return a + diff * t;
}

export class PedestrianManager {
  public readonly root: THREE.Group;
  private readonly torsoMesh: THREE.InstancedMesh;
  private readonly headMesh: THREE.InstancedMesh;
  private readonly legsMesh: THREE.InstancedMesh;
  private readonly dummy = new THREE.Object3D();
  private readonly color = new THREE.Color();
  private prevFrame: PedFrame | null = null;
  private currFrame: PedFrame | null = null;
  private lastTickArrivalMs = 0;

  constructor() {
    this.root = new THREE.Group();

    const torsoGeom = new THREE.BoxGeometry(0.42, 0.58, 0.24);
    torsoGeom.translate(0, 0.92, 0);
    const torsoMat = new THREE.MeshStandardMaterial({ roughness: 0.72, metalness: 0.04 });
    this.torsoMesh = new THREE.InstancedMesh(torsoGeom, torsoMat, MAX_PEDESTRIANS);
    this.torsoMesh.count = 0;
    this.torsoMesh.castShadow = true;
    this.torsoMesh.frustumCulled = false;

    const headGeom = new THREE.SphereGeometry(0.14, 10, 8);
    headGeom.translate(0, 1.38, 0);
    const headMat = new THREE.MeshStandardMaterial({ color: 0xb97d56, roughness: 0.65, metalness: 0.02 });
    this.headMesh = new THREE.InstancedMesh(headGeom, headMat, MAX_PEDESTRIANS);
    this.headMesh.count = 0;
    this.headMesh.castShadow = true;
    this.headMesh.frustumCulled = false;

    const legsGeom = new THREE.CylinderGeometry(0.13, 0.11, 0.64, 8);
    legsGeom.translate(0, 0.34, 0);
    const legsMat = new THREE.MeshStandardMaterial({ color: 0x1f2937, roughness: 0.85, metalness: 0.02 });
    this.legsMesh = new THREE.InstancedMesh(legsGeom, legsMat, MAX_PEDESTRIANS);
    this.legsMesh.count = 0;
    this.legsMesh.frustumCulled = false;

    this.root.add(this.legsMesh, this.torsoMesh, this.headMesh);
  }

  public clear(): void {
    this.prevFrame = null;
    this.currFrame = null;
    this.torsoMesh.count = 0;
    this.headMesh.count = 0;
    this.legsMesh.count = 0;
  }

  public pushTick(simTime: number, pedestrians: PedestrianState[] | undefined): void {
    const map = new Map<string, PedestrianState>();
    if (pedestrians) {
      for (const p of pedestrians) {
        map.set(p.id, p);
      }
    }
    if (this.currFrame && simTime <= this.currFrame.simTime) {
      if (simTime < this.currFrame.simTime) {
        this.prevFrame = null;
      }
    } else if (this.currFrame) {
      this.prevFrame = this.currFrame;
    }
    this.currFrame = { simTime, peds: map };
    this.lastTickArrivalMs = performance.now();
  }

  public update(speed: number, paused: boolean): void {
    if (!this.currFrame) {
      this.torsoMesh.count = 0;
      this.headMesh.count = 0;
      this.legsMesh.count = 0;
      return;
    }

    let alpha = 1.0;
    if (this.prevFrame && !paused) {
      const dtSim = Math.max(0.05, this.currFrame.simTime - this.prevFrame.simTime);
      const dtReal = dtSim / Math.max(0.1, speed);
      alpha = Math.min(1.0, Math.max(0.0, (performance.now() - this.lastTickArrivalMs) / (dtReal * 1000)));
    } else if (paused && this.prevFrame) {
      alpha = 1.0;
    }

    const nowSec = performance.now() * 0.001;
    let count = 0;
    for (const [pid, curr] of this.currFrame.peds.entries()) {
      if (count >= MAX_PEDESTRIANS) break;
      const prev = this.prevFrame?.peds.get(pid);
      let x = curr.x;
      let y = curr.y;
      let yaw = -((curr.angle * Math.PI) / 180) + Math.PI;
      if (prev && Math.hypot(curr.x - prev.x, curr.y - prev.y) < 12.0) {
        x = prev.x + (curr.x - prev.x) * alpha;
        y = prev.y + (curr.y - prev.y) * alpha;
        const prevYaw = -((prev.angle * Math.PI) / 180) + Math.PI;
        yaw = lerpAngleRad(prevYaw, yaw, alpha);
      }

      const stride = curr.speed > 0.15 ? Math.sin(nowSec * 9.0 + count * 1.3) * 0.05 : 0.0;
      this.dummy.position.set(x, 0.22 + Math.abs(stride), -y);
      this.dummy.rotation.set(0, yaw, 0);
      this.dummy.scale.set(1, 1, 1);
      this.dummy.updateMatrix();

      this.torsoMesh.setMatrixAt(count, this.dummy.matrix);
      this.headMesh.setMatrixAt(count, this.dummy.matrix);
      this.legsMesh.setMatrixAt(count, this.dummy.matrix);

      let hash = 0;
      for (let i = 0; i < pid.length; i++) {
        hash = (hash * 31 + pid.charCodeAt(i)) | 0;
      }
      this.color.setHex(CLOTHING_PALETTE[Math.abs(hash) % CLOTHING_PALETTE.length]);
      this.torsoMesh.setColorAt(count, this.color);
      count++;
    }

    this.torsoMesh.count = count;
    this.headMesh.count = count;
    this.legsMesh.count = count;
    this.torsoMesh.instanceMatrix.needsUpdate = true;
    this.headMesh.instanceMatrix.needsUpdate = true;
    this.legsMesh.instanceMatrix.needsUpdate = true;
    if (this.torsoMesh.instanceColor) {
      this.torsoMesh.instanceColor.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.torsoMesh.geometry.dispose();
    (this.torsoMesh.material as THREE.Material).dispose();
    this.headMesh.geometry.dispose();
    (this.headMesh.material as THREE.Material).dispose();
    this.legsMesh.geometry.dispose();
    (this.legsMesh.material as THREE.Material).dispose();
  }
}
