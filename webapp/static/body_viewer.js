// 3D view of the body models fitted to a run's skeleton (source/fit_body_models.py): each model's mesh, skinned to
// its skeleton, posed frame by frame with the fitted joint rotations and root positions.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const viewer = document.getElementById("body-viewer");
const canvas = viewer.querySelector("canvas");
const slider = viewer.querySelector("input[type=range]");
const playButton = viewer.querySelector("[data-play]");
const time = viewer.querySelector("[data-time]");
const fitError = viewer.querySelector("[data-error]");

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(devicePixelRatio);
const scene = new THREE.Scene();
scene.add(new THREE.HemisphereLight(0xffffff, 0x404249, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(3, 6, 4);
scene.add(sun, new THREE.GridHelper(20, 40, 0x80848e, 0x4e5058));
const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 100);
const controls = new OrbitControls(camera, canvas);

const models = {};  // JSON url -> {motion, mesh, bones}
let current = null, frame = 0, playing = true, last = performance.now();

function build(motion) {
  const bones = motion.rest.map(() => new THREE.Bone());
  motion.parents.forEach((parent, j) => {  // rest offsets from the parent joint: the rest pose has no rotations
    const offset = motion.rest[j].map((x, i) => x - (parent < 0 ? 0 : motion.rest[parent][i]));
    bones[j].position.fromArray(offset);
    if (parent >= 0) bones[parent].add(bones[j]);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(motion.vertices, 3));
  geometry.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(motion.skinIndex, 4));
  geometry.setAttribute("skinWeight", new THREE.Float32BufferAttribute(motion.skinWeight, 4));
  geometry.setIndex(motion.faces);
  geometry.computeVertexNormals();
  const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshStandardMaterial({ color: 0x5865f2, roughness: 0.55 }));
  mesh.add(bones[motion.parents.indexOf(-1)]);
  mesh.bind(new THREE.Skeleton(bones));
  mesh.frustumCulled = false;  // its bounds are the rest pose's, not the walk's
  return { motion, mesh, bones };
}

function pose(k) {
  const { motion, bones } = current;
  bones[motion.parents.indexOf(-1)].position.fromArray(motion.translation[k]);
  motion.animated.forEach((j, a) => bones[j].quaternion.fromArray(motion.rotations[k][a]));
  slider.value = k;
  time.textContent = `${(k / motion.fps).toFixed(2)} s`;
}

function lookAtWalk(motion) {  // from the side of the walk, the whole path in view
  const path = motion.translation, start = new THREE.Vector3(...path[0]), end = new THREE.Vector3(...path.at(-1));
  const centre = start.clone().add(end).multiplyScalar(0.5).setY(0.9);
  const across = end.clone().sub(start).setY(0).cross(new THREE.Vector3(0, 1, 0));
  if (across.lengthSq() < 1e-6) across.set(1, 0, 0);
  const distance = Math.max(4, start.distanceTo(end) * 1.4);
  camera.position.copy(centre).add(across.normalize().multiplyScalar(distance)).setY(1.8);
  controls.target.copy(centre);
}

async function show(url) {
  if (!models[url]) models[url] = build(await (await fetch(url)).json());
  if (current) scene.remove(current.mesh);
  if (!current) lookAtWalk(models[url].motion);
  current = models[url];
  scene.add(current.mesh);
  slider.max = current.motion.rotations.length - 1;
  fitError.textContent = `${current.motion.error_cm} cm`;
}

renderer.setAnimationLoop((now) => {
  const { clientWidth: width, clientHeight: height } = canvas;
  if (canvas.width !== Math.round(width * devicePixelRatio)) {
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  if (current) {
    const frames = current.motion.rotations.length;
    if (playing) frame = (frame + (now - last) / 1000 * current.motion.fps) % frames;
    pose(Math.min(Math.floor(frame), frames - 1));
  }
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
viewer.querySelectorAll("input[name=body-model]").forEach((input) => input.addEventListener("change", () => show(input.value)));
show(viewer.querySelector("input[name=body-model]:checked").value);
