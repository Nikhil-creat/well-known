import * as THREE from 'three'

export function initScene(canvas) {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true })
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
  const scene = new THREE.Scene()
  scene.fog = new THREE.FogExp2(0x070b18, 0.035)
  const camera = new THREE.PerspectiveCamera(60, 1, 0.1, 200)
  camera.position.set(0, 0, 14)

  const mobile = innerWidth < 760
  const N = mobile ? 90 : 180
  const pos = new Float32Array(N * 3)
  const vel = []
  for (let i = 0; i < N; i++) {
    pos.set([(Math.random() - .5) * 28, (Math.random() - .5) * 18, (Math.random() - .5) * 18], i * 3)
    vel.push(new THREE.Vector3(Math.random() - .5, Math.random() - .5, Math.random() - .5).multiplyScalar(.004))
  }
  const pGeo = new THREE.BufferGeometry()
  pGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  const points = new THREE.Points(pGeo, new THREE.PointsMaterial({ color: 0x00f5d4, size: .09, transparent: true, opacity: .9 }))
  scene.add(points)

  // neural-network style links between nearby nodes (recomputed each frame)
  const MAXL = N * 6
  const lPos = new Float32Array(MAXL * 6)
  const lGeo = new THREE.BufferGeometry()
  lGeo.setAttribute('position', new THREE.BufferAttribute(lPos, 3))
  lGeo.setDrawRange(0, 0)
  const lines = new THREE.LineSegments(lGeo, new THREE.LineBasicMaterial({ color: 0x7b5cff, transparent: true, opacity: .28 }))
  scene.add(lines)

  // glowing wireframe core
  const core = new THREE.Group()
  core.add(new THREE.Mesh(new THREE.IcosahedronGeometry(2.2, 1),
    new THREE.MeshBasicMaterial({ color: 0x00f5d4, wireframe: true, transparent: true, opacity: .5 })))
  core.add(new THREE.Mesh(new THREE.IcosahedronGeometry(1.2, 0),
    new THREE.MeshBasicMaterial({ color: 0x7b5cff, wireframe: true, transparent: true, opacity: .8 })))
  const ring = new THREE.Mesh(new THREE.TorusGeometry(3.4, .015, 8, 120), new THREE.MeshBasicMaterial({ color: 0x7b5cff }))
  ring.rotation.x = Math.PI / 2.4
  core.add(ring)
  core.position.x = mobile ? 0 : 5
  scene.add(core)

  const mouse = { x: 0, y: 0 }
  addEventListener('pointermove', e => { mouse.x = e.clientX / innerWidth - .5; mouse.y = e.clientY / innerHeight - .5 })

  function resize() {
    const w = innerWidth, h = innerHeight
    renderer.setSize(w, h, false)
    camera.aspect = w / h
    camera.updateProjectionMatrix()
    core.position.x = w < 760 ? 0 : 5
  }
  addEventListener('resize', resize); resize()

  const clock = new THREE.Clock()
  const LINK = 3.2
  function frame() {
    const t = clock.getElapsedTime()
    const p = pGeo.attributes.position.array
    if (!reduce) for (let i = 0; i < N; i++) {
      for (let k = 0; k < 3; k++) p[i * 3 + k] += vel[i].getComponent(k)
      if (Math.abs(p[i * 3]) > 14) vel[i].x *= -1
      if (Math.abs(p[i * 3 + 1]) > 9) vel[i].y *= -1
      if (Math.abs(p[i * 3 + 2]) > 9) vel[i].z *= -1
    }
    pGeo.attributes.position.needsUpdate = true
    let n = 0
    for (let i = 0; i < N && n < MAXL; i++) for (let j = i + 1; j < N && n < MAXL; j++) {
      const dx = p[i * 3] - p[j * 3], dy = p[i * 3 + 1] - p[j * 3 + 1], dz = p[i * 3 + 2] - p[j * 3 + 2]
      if (dx * dx + dy * dy + dz * dz < LINK * LINK) {
        lPos.set([p[i * 3], p[i * 3 + 1], p[i * 3 + 2], p[j * 3], p[j * 3 + 1], p[j * 3 + 2]], n * 6); n++
      }
    }
    lGeo.setDrawRange(0, n * 2)
    lGeo.attributes.position.needsUpdate = true

    if (!reduce) { core.rotation.y = t * .25; core.rotation.x = t * .12; ring.rotation.z = t * .4 }
    // parallax + scroll-driven camera drift
    const sc = scrollY / Math.max(1, document.body.scrollHeight - innerHeight)
    camera.position.x += (mouse.x * 2 - camera.position.x) * .04
    camera.position.y += (-mouse.y * 1.5 - sc * 6 - camera.position.y) * .04
    camera.lookAt(0, -sc * 6, 0)
    renderer.render(scene, camera)
    requestAnimationFrame(frame)
  }
  frame()
}
