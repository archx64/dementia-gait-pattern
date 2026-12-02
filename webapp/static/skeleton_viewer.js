// 3D view of a run's skeleton (source/pose_estimation.py: COCO-WholeBody keypoints in metres, Y up, floor at 0): the
// body and feet keypoints, the ones both pose modes fill, joined by bones and played frame by frame.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";

const JOINTS = 23;  // 0-16 body, 17-22 feet (big toe, small toe, heel; left then right)
const BONES = [
  [0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16], [15, 17], [15, 18], [15, 19], [16, 20], [16, 21], [16, 22],
];
const LEFT = new Set([1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 19]), RIGHT = new Set([2, 4, 6, 8, 10, 12, 14, 16, 20, 21, 22]);
const side = (...js) => (js.every((j) => LEFT.has(j)) ? 0x5865f2 : js.every((j) => RIGHT.has(j)) ? 0xeb459e : 0x949ba4);
const colour = (...js) => new THREE.Color(side(...js));  // a joint's, or a bone's: grey across the middle

const viewer = document.getElementById("skeleton-viewer");
const canvas = viewer.querySelector("canvas");
const slider = viewer.querySelector("input[type=range]");
const playButton = viewer.querySelector("[data-play]");
const time = viewer.querySelector("[data-time]");
const fps = Number(viewer.dataset.fps);

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(devicePixelRatio);
const scene = new THREE.Scene();
scene.add(new THREE.HemisphereLight(0xffffff, 0x404249, 2.2), new THREE.GridHelper(20, 40, 0x80848e, 0x4e5058));
const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 100);
const controls = new OrbitControls(camera, canvas);

const joints = new THREE.InstancedMesh(new THREE.SphereGeometry(0.025), new THREE.MeshStandardMaterial(), JOINTS);
for (let j = 0; j < JOINTS; j++) joints.setColorAt(j, colour(j));
const boneLines = new LineSegmentsGeometry();
boneLines.setColors(BONES.flatMap(([a, b]) => [...colour(a, b).toArray(), ...colour(a, b).toArray()]));
const boneMaterial = new LineMaterial({ linewidth: 4, vertexColors: true });  // pixels
const bones = new LineSegments2(boneLines, boneMaterial);
joints.frustumCulled = bones.frustumCulled = false;  // their bounds change every frame
scene.add(joints, bones);

// frame k, joint j: [x, y, z]; empty cells (keypoints never seen) are NaN and leave their joint out
const rows = (await (await fetch(viewer.dataset.csv)).text()).trim().split("\n").slice(1);
const frames = rows.map((line) => {
  const v = line.split(",").map((cell) => (cell === "" ? NaN : Number(cell)));
  return Array.from({ length: JOINTS }, (_, j) => v.slice(1 + 3 * j, 4 + 3 * j));
});
slider.max = frames.length - 1;
let frame = 0, playing = true, last = performance.now();

function pose(k) {
  const matrix = new THREE.Matrix4();
  frames[k].forEach((p, j) => joints.setMatrixAt(j, matrix.makeTranslation(...p)));
  joints.instanceMatrix.needsUpdate = true;
  boneLines.setPositions(BONES.flatMap(([a, b]) => [...frames[k][a], ...frames[k][b]]));
  slider.value = k;
  time.textContent = `${(k / fps).toFixed(2)} s`;
}

// side-on to the walk with all of it in view: the box the pelvis (between the hips) moves in; the skeleton's floor
// alignment puts the walkway along x or z
const path = frames.map((f) => new THREE.Vector3(...f[11]).add(new THREE.Vector3(...f[12])).multiplyScalar(0.5));
const box = new THREE.Box3().setFromPoints(path.filter((p) => Number.isFinite(p.x)));
const centre = box.getCenter(new THREE.Vector3()).setY(0.9), size = box.getSize(new THREE.Vector3());
const across = size.x > size.z ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
camera.position.copy(centre).add(across.multiplyScalar(Math.max(4, Math.max(size.x, size.z) * 1.4))).setY(1.8);
controls.target.copy(centre);

renderer.setAnimationLoop((now) => {
  const { clientWidth: width, clientHeight: height } = canvas;
  if (canvas.width !== Math.round(width * devicePixelRatio)) {
    renderer.setSize(width, height, false);
    boneMaterial.resolution.set(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  // a frame's timestamp can precede the clock reading taken while this script ran: never step back
  if (playing) frame = (frame + Math.max(0, now - last) / 1000 * fps) % frames.length;
  pose(Math.min(Math.floor(frame), frames.length - 1));
  last = now;
  controls.update();
  renderer.render(scene, camera);
});

playButton.addEventListener("click", () => {
  playing = !playing;
  playButton.textContent = playing ? "Pause" : "Play";
});
slider.addEventListener("input", () => {
  playing = false;
  playButton.textContent = "Play";
  frame = Number(slider.value);
});
