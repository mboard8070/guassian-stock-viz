import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

// ── Shader code ──────────────────────────────────────────────────────────────

const vertexShader = /* glsl */ `
  attribute vec3 offset;
  attribute float scale;
  attribute vec3 color;
  attribute float opacity;
  attribute float sharpness;
  attribute float barIndex;
  attribute float volWeight;
  attribute float strikePhase;

  uniform float uMaxBar;
  uniform float uTime;
  uniform float uScaleMult;

  varying vec2 vUv;
  varying vec3 vColor;
  varying float vOpacity;
  varying float vSharpness;
  varying float vSparkle;
  varying float vFresnel;

  // ── Simplex-style 3D noise for curl noise displacement ──────────────
  vec3 mod289(vec3 x) { return x - floor(x * (1.0/289.0)) * 289.0; }
  vec4 mod289(vec4 x) { return x - floor(x * (1.0/289.0)) * 289.0; }
  vec4 permute(vec4 x) { return mod289(((x*34.0)+1.0)*x); }
  vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

  float snoise(vec3 v) {
    const vec2 C = vec2(1.0/6.0, 1.0/3.0);
    const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
    vec3 i = floor(v + dot(v, C.yyy));
    vec3 x0 = v - i + dot(i, C.xxx);
    vec3 g = step(x0.yzx, x0.xyz);
    vec3 l = 1.0 - g;
    vec3 i1 = min(g.xyz, l.zxy);
    vec3 i2 = max(g.xyz, l.zxy);
    vec3 x1 = x0 - i1 + C.xxx;
    vec3 x2 = x0 - i2 + C.yyy;
    vec3 x3 = x0 - D.yyy;
    i = mod289(i);
    vec4 p = permute(permute(permute(
      i.z + vec4(0.0, i1.z, i2.z, 1.0))
      + i.y + vec4(0.0, i1.y, i2.y, 1.0))
      + i.x + vec4(0.0, i1.x, i2.x, 1.0));
    float n_ = 0.142857142857;
    vec3 ns = n_ * D.wyz - D.xzx;
    vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
    vec4 x_ = floor(j * ns.z);
    vec4 y_ = floor(j - 7.0 * x_);
    vec4 x = x_ * ns.x + ns.yyyy;
    vec4 y = y_ * ns.x + ns.yyyy;
    vec4 h = 1.0 - abs(x) - abs(y);
    vec4 b0 = vec4(x.xy, y.xy);
    vec4 b1 = vec4(x.zw, y.zw);
    vec4 s0 = floor(b0)*2.0 + 1.0;
    vec4 s1 = floor(b1)*2.0 + 1.0;
    vec4 sh = -step(h, vec4(0.0));
    vec4 a0 = b0.xzyw + s0.xzyw*sh.xxyy;
    vec4 a1 = b1.xzyw + s1.xzyw*sh.zzww;
    vec3 p0 = vec3(a0.xy, h.x);
    vec3 p1 = vec3(a0.zw, h.y);
    vec3 p2 = vec3(a1.xy, h.z);
    vec3 p3 = vec3(a1.zw, h.w);
    vec4 norm = taylorInvSqrt(vec4(dot(p0,p0), dot(p1,p1), dot(p2,p2), dot(p3,p3)));
    p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
    vec4 m = max(0.6 - vec4(dot(x0,x0), dot(x1,x1), dot(x2,x2), dot(x3,x3)), 0.0);
    m = m * m;
    return 42.0 * dot(m*m, vec4(dot(p0,x0), dot(p1,x1), dot(p2,x2), dot(p3,x3)));
  }

  // Curl noise: divergence-free flow field from noise
  vec3 curlNoise(vec3 p) {
    float e = 0.1;
    float n1, n2;
    vec3 curl;
    n1 = snoise(p + vec3(0, e, 0));
    n2 = snoise(p - vec3(0, e, 0));
    float a = (n1 - n2) / (2.0 * e);
    n1 = snoise(p + vec3(0, 0, e));
    n2 = snoise(p - vec3(0, 0, e));
    float b = (n1 - n2) / (2.0 * e);
    curl.x = a - b;
    n1 = snoise(p + vec3(0, 0, e));
    n2 = snoise(p - vec3(0, 0, e));
    a = (n1 - n2) / (2.0 * e);
    n1 = snoise(p + vec3(e, 0, 0));
    n2 = snoise(p - vec3(e, 0, 0));
    b = (n1 - n2) / (2.0 * e);
    curl.y = a - b;
    n1 = snoise(p + vec3(e, 0, 0));
    n2 = snoise(p - vec3(e, 0, 0));
    a = (n1 - n2) / (2.0 * e);
    n1 = snoise(p + vec3(0, e, 0));
    n2 = snoise(p - vec3(0, e, 0));
    b = (n1 - n2) / (2.0 * e);
    curl.z = a - b;
    return curl;
  }

  void main() {
    vUv = uv * 2.0 - 1.0;
    vSharpness = sharpness;
    vSparkle = 0.0;
    vFresnel = 0.0;

    // Hide splats beyond the current replay cutoff
    // barIndex < 0 means "always visible" (prediction, divider, etc.)
    if (barIndex >= 0.0 && barIndex > uMaxBar) {
      vOpacity = 0.0;
      vColor = color;
      gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
      return;
    }

    // ── Organic flow: layered curl noise displacement ──────────────────
    // Slow large-scale drift + medium turbulence + fast micro-jitter
    float distFromCenter = length(offset) * 0.08;  // edge splats move more
    float flowAmp = 0.15 + distFromCenter * 0.3;

    vec3 flowPos = offset;
    // Layer 1: slow macro flow (glacial deformation)
    flowPos += curlNoise(offset * 0.12 + uTime * 0.025) * flowAmp * 0.7;
    // Layer 2: medium turbulence (internal currents)
    flowPos += curlNoise(offset * 0.35 + uTime * 0.08) * flowAmp * 0.3;
    // Layer 3: fast micro-jitter (particle diffusion at edges)
    flowPos += curlNoise(offset * 1.5 + uTime * 0.4) * flowAmp * 0.08;

    // ── Breathing: slow rhythmic expansion/contraction ─────────────────
    float breath = sin(uTime * 0.4) * 0.5 + 0.5;  // 0→1 at ~0.4 Hz
    float breathScale = 1.0 + (breath - 0.5) * 0.06;  // ±3% scale
    flowPos *= breathScale;

    // ── Color animation: slow hue cycling per splat ────────────────────
    float phase = dot(offset, vec3(127.1, 311.7, 74.7));
    float hueShift = snoise(offset * 0.2 + uTime * 0.04) * 0.12;
    vec3 animColor = color;
    // Rotate hue in RGB space (approximate)
    float cosH = cos(hueShift * 6.283);
    float sinH = sin(hueShift * 6.283);
    animColor = vec3(
      color.r * (0.667 + cosH * 0.333) + color.g * (0.333 - cosH * 0.333 + sinH * 0.577) + color.b * (0.333 - cosH * 0.333 - sinH * 0.577),
      color.r * (0.333 - cosH * 0.333 - sinH * 0.577) + color.g * (0.667 + cosH * 0.333) + color.b * (0.333 - cosH * 0.333 + sinH * 0.577),
      color.r * (0.333 - cosH * 0.333 + sinH * 0.577) + color.g * (0.333 - cosH * 0.333 - sinH * 0.577) + color.b * (0.667 + cosH * 0.333)
    );
    vColor = animColor;

    // ── Sparkle zone: replay flash ─────────────────────────────────────
    float edgeDist = uMaxBar - barIndex;
    float sparkleWindow = 2.5;
    float sparkleRaw = barIndex >= 0.0 && edgeDist < sparkleWindow
      ? (1.0 - edgeDist / sparkleWindow) : 0.0;

    float volBoost = 0.3 + volWeight * 0.7;
    vSparkle = sparkleRaw * sparkleRaw * volBoost;

    float shimmer = sin(uTime * (8.0 + volWeight * 12.0) + phase) * 0.5 + 0.5;
    vSparkle *= (0.5 + shimmer * 0.5);

    // Fade in splats near the cutoff edge
    float edgeFade = barIndex >= 0.0 ? smoothstep(uMaxBar - 3.0, uMaxBar - 0.5, barIndex) : 0.0;
    vOpacity = opacity * (1.0 - edgeFade * 0.3);
    vOpacity += vSparkle * opacity * 5.0;

    // ── Lightning strike animation ─────────────────────────────────────
    float strikeSizeBoost = 0.0;
    if (strikePhase > 0.0 && barIndex >= 0.0) {
      float strikeWindow = 4.0;
      if (edgeDist >= 0.0 && edgeDist < strikeWindow) {
        float wavefront = 1.0 - edgeDist / strikeWindow;
        float revealed = smoothstep(strikePhase - 0.1, strikePhase, wavefront);
        vOpacity *= revealed;
        float flashDist = wavefront - strikePhase;
        if (flashDist > -0.05 && flashDist < 0.25) {
          float strikeFlash = exp(-flashDist * flashDist * 80.0);
          vSparkle += strikeFlash * volBoost * 4.0;
          strikeSizeBoost = strikeFlash * 2.5 * volBoost;
        }
        if (wavefront > strikePhase) {
          float afterglow = exp(-(wavefront - strikePhase) * 5.0);
          float flicker = sin(uTime * 20.0 + phase * 3.0) * 0.5 + 0.5;
          vSparkle += afterglow * flicker * volBoost * 1.5;
        }
      }
    }

    // Size boost from sparkle + breathing
    float sizeBoost = 1.0 + vSparkle * (0.5 + volWeight * 1.5) + strikeSizeBoost;

    vec3 cameraRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
    vec3 cameraUp    = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);

    float finalScale = scale * sizeBoost * uScaleMult;
    vec3 worldPos = flowPos
      + cameraRight * position.x * finalScale
      + cameraUp    * position.y * finalScale;

    // ── Fresnel rim glow: wet/molten edge illumination ─────────────────
    vec3 viewDir = normalize(cameraPosition - worldPos);
    // Approximate view-facing normal for billboards
    vec3 faceNormal = normalize(cameraPosition - flowPos);
    vFresnel = pow(1.0 - abs(dot(viewDir, faceNormal)), 3.0);

    gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
  }
`;

const fragmentShader = /* glsl */ `
  uniform float uOpacityMult;

  varying vec2 vUv;
  varying vec3 vColor;
  varying float vOpacity;
  varying float vSharpness;
  varying float vSparkle;
  varying float vFresnel;

  void main() {
    float dist = length(vUv);
    // Per-splat sharpness: low = soft fog, high = crisp defined edge
    float alpha = exp(-dist * dist * vSharpness);
    alpha *= smoothstep(1.0, 0.5, dist);
    alpha *= vOpacity * uOpacityMult;

    if (alpha < 0.001) discard;

    // Sparkle: boost brightness toward white, concentrated at center
    float centerGlow = exp(-dist * dist * 6.0);
    vec3 sparkleColor = vColor + vSparkle * (1.2 + centerGlow * 3.0);

    // Fresnel rim glow: edges catch light like wet/molten surface
    vec3 rimColor = sparkleColor * 1.4 + vec3(0.08, 0.12, 0.2);
    sparkleColor = mix(sparkleColor, rimColor, vFresnel * 0.5);

    // Iridescent color shift at edges (digital oil-film effect)
    vec3 iriShift = 0.08 * sin(vFresnel * 12.56 + vec3(0.0, 2.09, 4.18));
    sparkleColor += iriShift * vFresnel;

    // Soft-clamp color to prevent additive blowout
    vec3 clamped = sparkleColor * (1.0 / (1.0 + sparkleColor * 0.3));
    gl_FragColor = vec4(clamped, alpha);
  }
`;

// ── Scene setup ──────────────────────────────────────────────────────────────

const canvas = document.getElementById("canvas");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x020208);
renderer.autoClear = false;

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  55,
  window.innerWidth / window.innerHeight,
  0.1,
  500
);
camera.position.set(0, 2, 18);

// ── Bloom post-processing ─────────────────────────────────────────────────
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  0.25,   // strength — dialed back to show volumetric detail
  0.4,    // radius — tighter spread
  0.3     // threshold — raised to preserve subtle splats
);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.3;
controls.minDistance = 4;
controls.maxDistance = 80;

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  composer.setSize(window.innerWidth, window.innerHeight);
});

// ── Helpers ──────────────────────────────────────────────────────────────────

function gaussRand() {
  const u1 = Math.random() || 1e-10;
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Sharpness constants — defines how crisp vs. foggy each splat type is
const SHARP = {
  fog: 1.0,         // very soft, diffuse — more cloud-like
  body: 2.0,        // softer gaussian — more volumetric overlap
  core: 3.0,        // tighter, more defined
  membrane: 5.5,    // crisp edge definition (softened)
  wick: 4.0,        // sharp directional jets (softened)
  outlier: 3.5,     // punchy bursts (softened)
  prediction: 1.5,  // dreamy, speculative
  predEdge: 3.0,    // slightly defined prediction boundary
  lightning: 10.0,  // razor-sharp electric bolt (still crisp)
};

// ── Mesh builder from splat array ────────────────────────────────────────────

function buildMeshFromSplats(splats, blending = THREE.AdditiveBlending) {
  const count = splats.length;

  const baseGeo = new THREE.PlaneGeometry(1, 1);
  const geo = new THREE.InstancedBufferGeometry();
  geo.index = baseGeo.index;
  geo.attributes.position = baseGeo.attributes.position;
  geo.attributes.uv = baseGeo.attributes.uv;
  geo.instanceCount = count;

  const offsets = new Float32Array(count * 3);
  const scales = new Float32Array(count);
  const colors = new Float32Array(count * 3);
  const opacities = new Float32Array(count);
  const sharpnesses = new Float32Array(count);
  const barIndices = new Float32Array(count);
  const volWeights = new Float32Array(count);
  const strikePhases = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const s = splats[i];
    offsets[i * 3]     = s.x;
    offsets[i * 3 + 1] = s.y;
    offsets[i * 3 + 2] = s.z;
    scales[i]          = s.size;
    colors[i * 3]      = s.color.r;
    colors[i * 3 + 1]  = s.color.g;
    colors[i * 3 + 2]  = s.color.b;
    opacities[i]       = s.opacity;
    sharpnesses[i]     = s.sharpness || SHARP.body;
    barIndices[i]      = s.barIndex !== undefined ? s.barIndex : -1;
    volWeights[i]      = s.volWeight !== undefined ? s.volWeight : 0.0;
    strikePhases[i]    = s.strikePhase || 0.0;
  }

  geo.setAttribute("offset",      new THREE.InstancedBufferAttribute(offsets, 3));
  geo.setAttribute("scale",       new THREE.InstancedBufferAttribute(scales, 1));
  geo.setAttribute("color",       new THREE.InstancedBufferAttribute(colors, 3));
  geo.setAttribute("opacity",     new THREE.InstancedBufferAttribute(opacities, 1));
  geo.setAttribute("sharpness",   new THREE.InstancedBufferAttribute(sharpnesses, 1));
  geo.setAttribute("barIndex",    new THREE.InstancedBufferAttribute(barIndices, 1));
  geo.setAttribute("volWeight",   new THREE.InstancedBufferAttribute(volWeights, 1));
  geo.setAttribute("strikePhase", new THREE.InstancedBufferAttribute(strikePhases, 1));

  const material = new THREE.ShaderMaterial({
    vertexShader,
    fragmentShader,
    transparent: true,
    depthWrite: false,
    blending,
    uniforms: {
      uMaxBar:      { value: 99999.0 },  // show all by default
      uTime:        { value: 0.0 },
      uOpacityMult: { value: 1.0 },
      uScaleMult:   { value: 1.0 },
    },
  });

  return new THREE.Mesh(geo, material);
}

// ── Splat generation from stock data ─────────────────────────────────────────

let currentMeshes = [];
let totalBars = 0;  // for replay

// Store layout params for prediction rendering
let lastLayout = null;

function buildSplats(stockData) {
  const points = stockData.data;
  const n = points.length;
  if (n === 0) return;

  // Compute normalization ranges
  let minPrice = Infinity, maxPrice = -Infinity;
  let minVol = Infinity, maxVol = -Infinity;
  for (const p of points) {
    minPrice = Math.min(minPrice, p.low);
    maxPrice = Math.max(maxPrice, p.high);
    minVol = Math.min(minVol, p.volume);
    maxVol = Math.max(maxVol, p.volume);
  }
  const priceRange = maxPrice - minPrice || 1;
  const priceMid = (maxPrice + minPrice) / 2;
  const volRange = maxVol - minVol || 1;

  // Save layout for prediction layer
  lastLayout = { n, priceRange, priceMid, volRange, minVol, maxVol, minPrice, maxPrice };

  // Precompute per-bar normalized volume (0-1) for sparkle weighting
  const barVolNorms = new Array(n);
  for (let i = 0; i < n; i++) {
    barVolNorms[i] = (points[i].volume - minVol) / volRange;
  }

  // Rolling volatility
  const returns = [];
  for (let i = 1; i < n; i++) {
    returns.push((points[i].close - points[i - 1].close) / points[i - 1].close);
  }
  returns.unshift(0);

  const volWindow = Math.min(10, Math.floor(n / 3));
  const rollingVol = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    const start = Math.max(0, i - volWindow + 1);
    const slice = returns.slice(start, i + 1);
    const mean = slice.reduce((a, b) => a + b, 0) / slice.length;
    const variance = slice.reduce((a, b) => a + (b - mean) ** 2, 0) / slice.length;
    rollingVol[i] = Math.sqrt(variance);
  }
  const maxRollingVol = Math.max(...rollingVol) || 1;

  // Outlier detection
  const bodies = points.map(p => Math.abs(p.close - p.open));
  const avgBody = bodies.reduce((a, b) => a + b, 0) / n;
  const stdBody = Math.sqrt(bodies.reduce((a, b) => a + (b - avgBody) ** 2, 0) / n) || 1;

  // Scene dimensions
  const sceneWidth = 22;
  const sceneHeight = 12;
  const sceneDepth = 10;

  // Colors
  // Anadol-inspired palette: deep teals/blues with warm coral/amber counterpoints
  const colorCrash   = new THREE.Color(0.35, 0.03, 0.12);   // deep crimson
  const colorDown    = new THREE.Color(0.06, 0.12, 0.45);    // deep ocean blue
  const colorFlat    = new THREE.Color(0.1, 0.18, 0.35);     // midnight teal
  const colorUp      = new THREE.Color(0.5, 0.35, 0.12);     // warm amber
  const colorSurge   = new THREE.Color(0.55, 0.4, 0.1);      // golden amber
  const colorCore    = new THREE.Color(0.12, 0.25, 0.4);     // deep teal core
  const colorWick    = new THREE.Color(0.1, 0.5, 0.6);       // bright teal
  const colorOutlier = new THREE.Color(0.5, 0.12, 0.3);      // coral-magenta
  const colorMembrane = new THREE.Color(0.08, 0.3, 0.5);     // deep cerulean

  // Extended palette — teal-dominant with warm accents
  const colorMidUp    = new THREE.Color(0.35, 0.28, 0.1);   // warm amber mid-tone
  const colorMidDown  = new THREE.Color(0.08, 0.12, 0.4);   // deep indigo mid-tone
  const colorVolHigh  = new THREE.Color(0.4, 0.2, 0.08);    // burnt coral (high volume)
  const colorVolLow   = new THREE.Color(0.06, 0.15, 0.3);   // deep ocean (low volume)
  const colorEarly    = new THREE.Color(0.08, 0.2, 0.3);    // cool teal start
  const colorLate     = new THREE.Color(0.3, 0.15, 0.2);    // warm coral end

  const splats = [];

  // deltaColor now takes additional context for richer variation
  function deltaColor(deltaNorm, volIntensity, volNorm, timeFrac) {
    let base;
    if (deltaNorm > 0.001) {
      // Blend between two up-colors based on delta strength
      const strength = Math.min(deltaNorm * 12, 1);
      base = colorFlat.clone().lerp(colorMidUp, strength * 0.6);
      base.lerp(colorUp, strength);
      if (volIntensity > 0.5) {
        base.lerp(colorSurge, (volIntensity - 0.5) * 1.2 * Math.min(deltaNorm * 15, 0.7));
      }
    } else if (deltaNorm < -0.001) {
      const strength = Math.min(-deltaNorm * 12, 1);
      base = colorFlat.clone().lerp(colorMidDown, strength * 0.6);
      base.lerp(colorDown, strength);
      if (volIntensity > 0.5) {
        base.lerp(colorCrash, (volIntensity - 0.5) * 2 * Math.min(-deltaNorm * 20, 1));
      }
    } else {
      base = colorFlat.clone();
    }

    // Volume tints: high volume warms, low volume cools
    if (volNorm !== undefined) {
      base.lerp(volNorm > 0.5 ? colorVolHigh : colorVolLow, Math.abs(volNorm - 0.5) * 0.2);
    }

    // Time gradient: subtle shift across the period
    if (timeFrac !== undefined) {
      base.lerp(timeFrac < 0.5 ? colorEarly : colorLate, 0.06);
    }

    return base;
  }

  // Track current bar for replay tagging + volume weight for sparkle
  let _barIdx = -1;
  function pushSplat(s) {
    s.barIndex = _barIdx;
    s.volWeight = _barIdx >= 0 && _barIdx < n ? barVolNorms[_barIdx] : 0;
    splats.push(s);
  }

  // Add random hue/brightness jitter to a color
  function jitterColor(color, amount) {
    const c = color.clone();
    c.r = Math.max(0, c.r + (Math.random() - 0.5) * amount);
    c.g = Math.max(0, c.g + (Math.random() - 0.5) * amount);
    c.b = Math.max(0, c.b + (Math.random() - 0.5) * amount);
    return c;
  }

  // ── Pass 1: Dense body volume ──────────────────────────────────────────────

  for (let i = 0; i < n; i++) {
    _barIdx = i;
    const p = points[i];
    const t = i / (n - 1);

    const x = (t - 0.5) * sceneWidth;
    const yHigh  = ((p.high  - priceMid) / priceRange) * sceneHeight;
    const yLow   = ((p.low   - priceMid) / priceRange) * sceneHeight;
    const yClose = ((p.close - priceMid) / priceRange) * sceneHeight;
    const yOpen  = ((p.open  - priceMid) / priceRange) * sceneHeight;
    const volNorm = (p.volume - minVol) / volRange;
    const deltaNorm = (p.close - p.open) / priceRange;
    const volIntensity = rollingVol[i] / maxRollingVol;
    const color = deltaColor(deltaNorm, volIntensity, volNorm, t);

    const volatilityScatter = 1.0 + volIntensity * 3.0;
    const zThickness = 2.0 + volNorm * sceneDepth * 0.5 + volIntensity * sceneDepth * 0.8;

    const verticalSteps = 5 + Math.floor((volNorm + volIntensity) * 4);
    const zLayers = 2 + Math.floor((volNorm + volIntensity) * 2);

    for (let v = 0; v < verticalSteps; v++) {
      const yFrac = v / (verticalSteps - 1);
      const y = yLow + (yHigh - yLow) * yFrac;

      const distFromBody = Math.min(
        Math.abs(y - yClose) / (Math.abs(yHigh - yLow) || 1),
        Math.abs(y - yOpen) / (Math.abs(yHigh - yLow) || 1)
      );
      const bodyDensity = 1.0 - distFromBody * 0.6;

      for (let zl = 0; zl < zLayers; zl++) {
        const zFrac = zl / (zLayers - 1);
        const z = (zFrac - 0.5) * zThickness + gaussRand() * 0.5 * volatilityScatter;
        const zDist = Math.abs(z) / (zThickness * 0.5 || 1);
        const zFalloff = Math.exp(-zDist * zDist * 1.5);

        pushSplat({
          x: x + gaussRand() * 0.4 * volatilityScatter,
          y: y + gaussRand() * 0.3 * volatilityScatter,
          z,
          size: 1.0 + volNorm * 1.5 + volIntensity * 1.0 + Math.random() * 0.8,
          opacity: (0.006 + volNorm * 0.009 + volIntensity * 0.006) * bodyDensity * zFalloff,
          color: jitterColor(color.clone().lerp(colorCore, zFalloff * 0.1), 0.08),
          sharpness: SHARP.body,
        });
      }
    }

    // Dense core spine
    const coreCount = 2 + Math.floor(volIntensity * 2);
    for (let c = 0; c < coreCount; c++) {
      pushSplat({
        x: x + gaussRand() * 0.3 * volatilityScatter,
        y: yClose + gaussRand() * 0.4,
        z: gaussRand() * 1.5 * volatilityScatter,
        size: 1.5 + volNorm * 2.0 + volIntensity * 1.5 + Math.random() * 0.5,
        opacity: 0.012 + volNorm * 0.012 + volIntensity * 0.01,
        color: jitterColor(color.clone().lerp(colorCore, 0.1 + volIntensity * 0.1), 0.06),
        sharpness: SHARP.core,
      });
    }
  }

  // ── Pass 2: Membrane / edge definition ─────────────────────────────────────
  // Sharp, thin splats along the OHLC boundary that define the creature's skin

  for (let i = 0; i < n; i++) {
    _barIdx = i;
    const p = points[i];
    const t = i / (n - 1);
    const x = (t - 0.5) * sceneWidth;
    const yHigh  = ((p.high  - priceMid) / priceRange) * sceneHeight;
    const yLow   = ((p.low   - priceMid) / priceRange) * sceneHeight;
    const yClose = ((p.close - priceMid) / priceRange) * sceneHeight;
    const yOpen  = ((p.open  - priceMid) / priceRange) * sceneHeight;
    const volNorm = (p.volume - minVol) / volRange;
    const volIntensity = rollingVol[i] / maxRollingVol;
    const deltaNorm = (p.close - p.open) / priceRange;
    const color = deltaColor(deltaNorm, volIntensity, volNorm, t);
    const zThickness = 2.0 + volNorm * sceneDepth * 0.5 + volIntensity * sceneDepth * 0.8;

    // Upper edge (high price boundary)
    for (let m = 0; m < 3; m++) {
      const zAngle = Math.random() * Math.PI * 2;
      const zR = (zThickness * 0.4) * Math.random();
      pushSplat({
        x: x + gaussRand() * 0.2,
        y: yHigh + gaussRand() * 0.1,
        z: Math.cos(zAngle) * zR,
        size: 0.4 + Math.random() * 0.6,
        opacity: 0.02 + volNorm * 0.012,
        color: jitterColor(color.clone().lerp(colorMembrane, 0.3 + Math.random() * 0.2), 0.06),
        sharpness: SHARP.membrane,
      });
    }

    // Lower edge (low price boundary)
    for (let m = 0; m < 3; m++) {
      const zAngle = Math.random() * Math.PI * 2;
      const zR = (zThickness * 0.4) * Math.random();
      pushSplat({
        x: x + gaussRand() * 0.2,
        y: yLow + gaussRand() * 0.1,
        z: Math.cos(zAngle) * zR,
        size: 0.4 + Math.random() * 0.6,
        opacity: 0.02 + volNorm * 0.012,
        color: jitterColor(color.clone().lerp(colorMembrane, 0.3 + Math.random() * 0.2), 0.06),
        sharpness: SHARP.membrane,
      });
    }

    // Open/close body edges — define the candle body boundary
    const bodyTop = Math.max(yOpen, yClose);
    const bodyBot = Math.min(yOpen, yClose);
    for (let m = 0; m < 2; m++) {
      const zR = (zThickness * 0.3) * (Math.random() * 0.5 + 0.5);
      // Top edge ring
      pushSplat({
        x: x + gaussRand() * 0.15,
        y: bodyTop + gaussRand() * 0.05,
        z: gaussRand() * zR,
        size: 0.5 + Math.random() * 0.4,
        opacity: 0.018 + volNorm * 0.01,
        color: color.clone().lerp(colorCore, 0.2),
        sharpness: SHARP.membrane,
      });
      // Bottom edge ring
      pushSplat({
        x: x + gaussRand() * 0.15,
        y: bodyBot + gaussRand() * 0.05,
        z: gaussRand() * zR,
        size: 0.5 + Math.random() * 0.4,
        opacity: 0.018 + volNorm * 0.01,
        color: color.clone().lerp(colorCore, 0.2),
        sharpness: SHARP.membrane,
      });
    }

    // Z-surface membrane — splats at the outer Z shell
    for (let m = 0; m < 4; m++) {
      const yPos = yLow + (yHigh - yLow) * Math.random();
      const zSign = Math.random() > 0.5 ? 1 : -1;
      pushSplat({
        x: x + gaussRand() * 0.3,
        y: yPos,
        z: zSign * zThickness * (0.4 + Math.random() * 0.1),
        size: 0.5 + Math.random() * 0.8,
        opacity: 0.02 + volNorm * 0.01,
        color: colorMembrane.clone().lerp(color, 0.4),
        sharpness: SHARP.membrane,
      });
    }
  }

  // ── Pass 3: Wick jets & outlier flares ─────────────────────────────────────

  for (let i = 0; i < n; i++) {
    _barIdx = i;
    const p = points[i];
    const t = i / (n - 1);
    const x = (t - 0.5) * sceneWidth;
    const yHigh  = ((p.high  - priceMid) / priceRange) * sceneHeight;
    const yLow   = ((p.low   - priceMid) / priceRange) * sceneHeight;
    const yClose = ((p.close - priceMid) / priceRange) * sceneHeight;
    const yOpen  = ((p.open  - priceMid) / priceRange) * sceneHeight;
    const volNorm = (p.volume - minVol) / volRange;
    const volIntensity = rollingVol[i] / maxRollingVol;

    const bodyTop = Math.max(yOpen, yClose);
    const bodyBot = Math.min(yOpen, yClose);
    const bodySize = bodyTop - bodyBot || 0.01;
    const upperWick = yHigh - bodyTop;
    const lowerWick = bodyBot - yLow;

    const isOutlier = Math.abs(p.close - p.open) > avgBody + 2 * stdBody;
    const hasLongUpperWick = upperWick > bodySize * 1.5;
    const hasLongLowerWick = lowerWick > bodySize * 1.5;

    // Upper wick jet
    if (upperWick > 0.01) {
      const wickIntensity = hasLongUpperWick ? 1.5 : 0.6;
      const jetColor = hasLongUpperWick
        ? colorWick.clone()
        : deltaColor((p.close - p.open) / priceRange, volIntensity).lerp(new THREE.Color(1, 1, 1), 0.3);

      const jetSplats = Math.floor(4 + wickIntensity * 8 + volIntensity * 6);
      for (let j = 0; j < jetSplats; j++) {
        const frac = Math.random();
        const spread = frac * wickIntensity * 2.0;
        pushSplat({
          x: x + gaussRand() * (0.2 + spread * 0.5),
          y: bodyTop + upperWick * frac + gaussRand() * 0.15,
          z: gaussRand() * (0.5 + spread * 2.0),
          size: (0.4 + Math.random() * 1.0) * (1.0 + wickIntensity),
          opacity: (0.01 + wickIntensity * 0.015) * (1.0 - frac * 0.5),
          color: jetColor.clone().multiplyScalar(0.7 + Math.random() * 0.5),
          sharpness: SHARP.wick,
        });
      }
    }

    // Lower wick jet
    if (lowerWick > 0.01) {
      const wickIntensity = hasLongLowerWick ? 1.5 : 0.6;
      const jetColor = hasLongLowerWick
        ? colorWick.clone().lerp(colorDown, 0.3)
        : deltaColor((p.close - p.open) / priceRange, volIntensity).lerp(colorDown, 0.3);

      const jetSplats = Math.floor(4 + wickIntensity * 8 + volIntensity * 6);
      for (let j = 0; j < jetSplats; j++) {
        const frac = Math.random();
        const spread = frac * wickIntensity * 2.0;
        pushSplat({
          x: x + gaussRand() * (0.2 + spread * 0.5),
          y: bodyBot - lowerWick * frac + gaussRand() * 0.15,
          z: gaussRand() * (0.5 + spread * 2.0),
          size: (0.4 + Math.random() * 1.0) * (1.0 + wickIntensity),
          opacity: (0.01 + wickIntensity * 0.015) * (1.0 - frac * 0.5),
          color: jetColor.clone().multiplyScalar(0.7 + Math.random() * 0.5),
          sharpness: SHARP.wick,
        });
      }
    }

    // Outlier radial burst
    if (isOutlier) {
      const burstCount = 15 + Math.floor(volIntensity * 20);
      const burstCenter = (yOpen + yClose) / 2;
      const burstColor = (p.close > p.open) ? colorSurge.clone() : colorCrash.clone();

      for (let b = 0; b < burstCount; b++) {
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        const r = 0.5 + Math.random() * 4.0 * (1.0 + volIntensity);

        pushSplat({
          x: x + r * Math.sin(phi) * Math.cos(theta),
          y: burstCenter + r * Math.sin(phi) * Math.sin(theta),
          z: r * Math.cos(phi),
          size: 0.6 + Math.random() * 2.0,
          opacity: 0.015 + Math.random() * 0.02,
          color: burstColor.clone().lerp(colorOutlier, Math.random() * 0.5),
          sharpness: SHARP.outlier,
        });
      }

      // Hot core
      for (let c = 0; c < 6; c++) {
        pushSplat({
          x: x + gaussRand() * 0.2,
          y: burstCenter + gaussRand() * 0.3,
          z: gaussRand() * 0.5,
          size: 1.5 + Math.random() * 1.5,
          opacity: 0.025 + Math.random() * 0.015,
          color: burstColor.clone().lerp(colorCore, 0.2 + Math.random() * 0.15),
          sharpness: SHARP.core,
        });
      }
    }
  }

  // ── Pass 4: Ambient fog envelope ───────────────────────────────────────────

  for (let i = 0; i < n; i++) {
    _barIdx = i;
    const p = points[i];
    const t = i / (n - 1);
    const x = (t - 0.5) * sceneWidth;
    const yClose = ((p.close - priceMid) / priceRange) * sceneHeight;
    const volNorm = (p.volume - minVol) / volRange;
    const volIntensity = rollingVol[i] / maxRollingVol;
    const deltaNorm = (p.close - p.open) / priceRange;
    const color = deltaColor(deltaNorm, volIntensity, volNorm, t);

    const fogCount = 5 + Math.floor((volNorm + volIntensity) * 7);
    for (let f = 0; f < fogCount; f++) {
      const fogRadius = 3.0 + Math.random() * 5.0 + volIntensity * 3.0;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = fogRadius * Math.cbrt(Math.random());

      pushSplat({
        x: x + r * Math.sin(phi) * Math.cos(theta),
        y: yClose + r * Math.sin(phi) * Math.sin(theta),
        z: r * Math.cos(phi),
        size: 2.5 + Math.random() * 4.0 + volIntensity * 2.0,
        opacity: 0.004 + Math.random() * 0.012,
        color: jitterColor(color.clone().lerp(new THREE.Color(0.04, 0.08, 0.18), 0.4 + Math.random() * 0.4), 0.1),
        sharpness: SHARP.fog,
      });
    }
  }

  // ── Precompute metrics for secondary structures ─────────────────────────

  // RSI (14-period)
  const rsiPeriod = Math.min(14, Math.floor(n / 3));
  const rsi = new Array(n).fill(50);
  if (n > rsiPeriod) {
    let avgGain = 0, avgLoss = 0;
    for (let i = 1; i <= rsiPeriod; i++) {
      const diff = points[i].close - points[i - 1].close;
      if (diff > 0) avgGain += diff; else avgLoss -= diff;
    }
    avgGain /= rsiPeriod;
    avgLoss /= rsiPeriod;
    rsi[rsiPeriod] = avgLoss === 0 ? 100 : 100 - 100 / (1 + avgGain / avgLoss);
    for (let i = rsiPeriod + 1; i < n; i++) {
      const diff = points[i].close - points[i - 1].close;
      const gain = diff > 0 ? diff : 0;
      const loss = diff < 0 ? -diff : 0;
      avgGain = (avgGain * (rsiPeriod - 1) + gain) / rsiPeriod;
      avgLoss = (avgLoss * (rsiPeriod - 1) + loss) / rsiPeriod;
      rsi[i] = avgLoss === 0 ? 100 : 100 - 100 / (1 + avgGain / avgLoss);
    }
  }

  // Local peaks and troughs (momentum reversals)
  const isLocalPeak = new Array(n).fill(false);
  const isLocalTrough = new Array(n).fill(false);
  const lookback = Math.max(2, Math.floor(n / 50));
  for (let i = lookback; i < n - lookback; i++) {
    let isPeak = true, isTrough = true;
    for (let j = 1; j <= lookback; j++) {
      if (points[i].high <= points[i - j].high || points[i].high <= points[i + j].high) isPeak = false;
      if (points[i].low >= points[i - j].low || points[i].low >= points[i + j].low) isTrough = false;
    }
    isLocalPeak[i] = isPeak;
    isLocalTrough[i] = isTrough;
  }

  // Rolling average volume (for spike detection)
  const volSma = new Array(n).fill(0);
  const volSmaLen = Math.min(20, Math.floor(n / 3));
  for (let i = 0; i < n; i++) {
    const start = Math.max(0, i - volSmaLen + 1);
    let sum = 0;
    for (let j = start; j <= i; j++) sum += points[j].volume;
    volSma[i] = sum / (i - start + 1);
  }

  // Tendril colors
  const colorTendrilBase = new THREE.Color(0.06, 0.12, 0.25);
  const colorVolPlume    = new THREE.Color(0.4, 0.2, 0.08);
  const colorRsiHot      = new THREE.Color(0.5, 0.18, 0.06);
  const colorRsiCold     = new THREE.Color(0.05, 0.2, 0.5);
  const colorGapArc      = new THREE.Color(0.1, 0.35, 0.3);
  const colorReversalUp  = new THREE.Color(0.4, 0.3, 0.1);
  const colorReversalDn  = new THREE.Color(0.06, 0.12, 0.4);

  // ── Pass 5: Momentum reversal spirals ──────────────────────────────────
  // At local peaks/troughs, spiral tendrils curl outward like tentacles

  for (let i = 0; i < n; i++) {
    _barIdx = i;
    if (!isLocalPeak[i] && !isLocalTrough[i]) continue;

    const p = points[i];
    const t = i / (n - 1);
    const x = (t - 0.5) * sceneWidth;
    const volIntensity = rollingVol[i] / maxRollingVol;
    const isPeak = isLocalPeak[i];
    const yAnchor = isPeak
      ? ((p.high - priceMid) / priceRange) * sceneHeight
      : ((p.low  - priceMid) / priceRange) * sceneHeight;
    const spiralColor = isPeak ? colorReversalUp.clone() : colorReversalDn.clone();

    // 2-3 spiral arms per reversal
    const armCount = 2 + Math.floor(Math.random() * 2);
    for (let arm = 0; arm < armCount; arm++) {
      const spiralDir = isPeak ? 1 : -1;
      let sx = x, sy = yAnchor, sz = 0;
      const baseAngle = (arm / armCount) * Math.PI * 2 + Math.random() * 0.5;
      const spiralTightness = 0.3 + Math.random() * 0.4;
      const steps = 8 + Math.floor(Math.random() * 8);

      for (let s = 0; s < steps; s++) {
        const progress = s / steps;
        const angle = baseAngle + progress * Math.PI * 2 * spiralTightness;
        const radius = 0.3 + progress * (2.0 + volIntensity * 2.5);

        sx = x + Math.cos(angle) * radius + gaussRand() * 0.15;
        sy = yAnchor + spiralDir * progress * (1.5 + volIntensity * 2.0) + Math.sin(angle) * radius * 0.3;
        sz = Math.sin(angle) * radius * 1.5 + gaussRand() * 0.3;

        const fade = 1.0 - progress * 0.7;

        pushSplat({
          x: sx, y: sy, z: sz,
          size: (0.5 + Math.random() * 1.0) * fade + 0.3,
          opacity: (0.008 + volIntensity * 0.008) * fade,
          color: spiralColor.clone().lerp(colorTendrilBase, progress * 0.6),
          sharpness: SHARP.body + (SHARP.fog - SHARP.body) * progress,
        });
      }
    }
  }

  // ── Pass 6: Volume surge plumes ────────────────────────────────────────
  // When volume exceeds 2x its moving average, billow perpendicular smoke plumes

  for (let i = 0; i < n; i++) {
    _barIdx = i;
    const p = points[i];
    const volRatio = volSma[i] > 0 ? p.volume / volSma[i] : 1;
    if (volRatio < 2.0) continue;

    const t = i / (n - 1);
    const x = (t - 0.5) * sceneWidth;
    const yClose = ((p.close - priceMid) / priceRange) * sceneHeight;
    const volIntensity = rollingVol[i] / maxRollingVol;
    const deltaNorm = (p.close - p.open) / priceRange;
    const intensity = Math.min((volRatio - 2.0) / 3.0, 1.0); // 0-1 for 2x-5x

    // Plume billows outward in Z and Y, perpendicular to the time axis
    const plumeCount = 6 + Math.floor(intensity * 12);
    const plumeColor = colorVolPlume.clone().lerp(
      deltaColor(deltaNorm, volIntensity), 0.3
    );

    for (let pl = 0; pl < plumeCount; pl++) {
      // Random walk that tends outward in Z
      let px = x, py = yClose, pz = 0;
      const zDir = Math.random() > 0.5 ? 1 : -1;
      let dz = zDir * (0.3 + Math.random() * 0.5);
      let dy = gaussRand() * 0.4;

      const steps = 4 + Math.floor(Math.random() * 6 + intensity * 4);
      for (let s = 0; s < steps; s++) {
        dy += gaussRand() * 0.2;
        dz += zDir * (0.05 + Math.random() * 0.1);
        px += gaussRand() * 0.3;
        py += dy;
        pz += dz;

        const fade = 1.0 - (s / steps) * 0.6;
        const expand = 1.0 + s * 0.3; // plume expands as it moves out

        pushSplat({
          x: px, y: py, z: pz,
          size: (0.8 + Math.random() * 1.2) * expand,
          opacity: (0.006 + intensity * 0.008) * fade,
          color: plumeColor.clone().multiplyScalar(0.6 + Math.random() * 0.4),
          sharpness: SHARP.fog + (SHARP.body - SHARP.fog) * fade * 0.5,
        });
      }
    }
  }

  // ── Pass 7: RSI whiskers ───────────────────────────────────────────────
  // Thin filaments extending up/down when RSI hits overbought (>70) or oversold (<30)

  for (let i = 0; i < n; i++) {
    _barIdx = i;
    const r = rsi[i];
    if (r > 30 && r < 70) continue;

    const p = points[i];
    const t = i / (n - 1);
    const x = (t - 0.5) * sceneWidth;
    const yClose = ((p.close - priceMid) / priceRange) * sceneHeight;
    const volIntensity = rollingVol[i] / maxRollingVol;

    const isOverbought = r >= 70;
    const extremity = isOverbought ? (r - 70) / 30 : (30 - r) / 30; // 0-1
    const whiskerDir = isOverbought ? 1 : -1;
    const whiskerColor = isOverbought ? colorRsiHot.clone() : colorRsiCold.clone();

    // 1-3 whiskers, longer and more numerous at extremes
    const whiskerCount = 1 + Math.floor(extremity * 2);
    for (let w = 0; w < whiskerCount; w++) {
      const length = 1.5 + extremity * 4.0;
      const steps = 5 + Math.floor(extremity * 6);
      let wy = yClose;
      let wz = 0;

      for (let s = 0; s < steps; s++) {
        const progress = s / steps;
        wy += whiskerDir * (length / steps) * (1.0 + gaussRand() * 0.15);
        wz += gaussRand() * 0.4;
        const fade = 1.0 - progress * 0.5;

        pushSplat({
          x: x + gaussRand() * (0.1 + progress * 0.4),
          y: wy,
          z: wz,
          size: (0.3 + Math.random() * 0.6) * (1.0 - progress * 0.3),
          opacity: (0.008 + extremity * 0.01) * fade,
          color: whiskerColor.clone().lerp(colorTendrilBase, progress * 0.5),
          sharpness: SHARP.wick * (1.0 - progress * 0.3),
        });
      }
    }
  }

  // ── Pass 8: Gap arcs ───────────────────────────────────────────────────
  // Dramatic arcing tendrils between gaps (current open vs previous close)

  for (let i = 1; i < n; i++) {
    _barIdx = i;
    const prev = points[i - 1];
    const curr = points[i];
    const gapSize = Math.abs(curr.open - prev.close) / priceRange;
    if (gapSize < 0.01) continue; // skip tiny gaps

    const t0 = (i - 1) / (n - 1);
    const t1 = i / (n - 1);
    const x0 = (t0 - 0.5) * sceneWidth;
    const x1 = (t1 - 0.5) * sceneWidth;
    const y0 = ((prev.close - priceMid) / priceRange) * sceneHeight;
    const y1 = ((curr.open  - priceMid) / priceRange) * sceneHeight;
    const volIntensity = rollingVol[i] / maxRollingVol;

    const gapIntensity = Math.min(gapSize / 0.05, 1.0); // 0-1 for 1%-5% gaps
    const gapDir = curr.open > prev.close ? 1 : -1;

    // Arc that bows outward in Z, like an electrical discharge
    const arcSplats = 6 + Math.floor(gapIntensity * 10);
    const arcHeight = (1.0 + gapIntensity * 3.0) * gapDir;

    for (let a = 0; a < arcSplats; a++) {
      const frac = (a + Math.random() * 0.5) / arcSplats;
      // Parabolic arc bowing outward
      const arcBow = Math.sin(frac * Math.PI); // peaks at middle
      const zBow = arcBow * (2.0 + gapIntensity * 4.0) * (Math.random() > 0.5 ? 1 : -1);

      pushSplat({
        x: x0 + (x1 - x0) * frac + gaussRand() * 0.2,
        y: y0 + (y1 - y0) * frac + arcBow * arcHeight * 0.3 + gaussRand() * 0.2,
        z: zBow + gaussRand() * 0.5,
        size: 0.5 + Math.random() * 1.0 + arcBow * 0.8,
        opacity: (0.008 + gapIntensity * 0.012) * (0.5 + arcBow * 0.5),
        color: colorGapArc.clone().lerp(
          deltaColor((curr.open - prev.close) / priceRange, volIntensity), 0.4
        ),
        sharpness: SHARP.wick - arcBow * (SHARP.wick - SHARP.body),
      });
    }

    // Small sparks at the arc endpoints
    for (let ep = 0; ep < 3; ep++) {
      pushSplat({
        x: x0 + gaussRand() * 0.15, y: y0 + gaussRand() * 0.15, z: gaussRand() * 0.5,
        size: 0.3 + Math.random() * 0.4,
        opacity: 0.012 + gapIntensity * 0.01,
        color: colorGapArc.clone().multiplyScalar(1.2),
        sharpness: SHARP.membrane,
      });
      pushSplat({
        x: x1 + gaussRand() * 0.15, y: y1 + gaussRand() * 0.15, z: gaussRand() * 0.5,
        size: 0.3 + Math.random() * 0.4,
        opacity: 0.012 + gapIntensity * 0.01,
        color: colorGapArc.clone().multiplyScalar(1.2),
        sharpness: SHARP.membrane,
      });
    }
  }

  // ── Pass 9: Inter-bar connective tissue ────────────────────────────────

  for (let i = 1; i < n; i++) {
    _barIdx = i;
    const prev = points[i - 1];
    const curr = points[i];
    const t0 = (i - 1) / (n - 1);
    const t1 = i / (n - 1);
    const x0 = (t0 - 0.5) * sceneWidth;
    const x1 = (t1 - 0.5) * sceneWidth;
    const y0 = ((prev.close - priceMid) / priceRange) * sceneHeight;
    const y1 = ((curr.open  - priceMid) / priceRange) * sceneHeight;
    const volNorm = ((prev.volume + curr.volume) / 2 - minVol) / volRange;
    const volIntensity = rollingVol[i] / maxRollingVol;
    const deltaNorm = (curr.open - prev.close) / priceRange;
    const color = deltaColor(deltaNorm, volIntensity, volNorm, t1);

    const bridgeCount = 3 + Math.floor((volNorm + volIntensity) * 5);
    for (let b = 0; b < bridgeCount; b++) {
      const frac = Math.random();
      const scatter = 1.0 + volIntensity * 2.0;
      pushSplat({
        x: x0 + (x1 - x0) * frac + gaussRand() * 0.5 * scatter,
        y: y0 + (y1 - y0) * frac + gaussRand() * 0.8 * scatter,
        z: gaussRand() * (2.0 + volNorm * 4.0 + volIntensity * 3.0),
        size: 1.0 + Math.random() * 2.0,
        opacity: 0.008 + volNorm * 0.012,
        color: jitterColor(color.clone().multiplyScalar(0.7 + Math.random() * 0.3), 0.08),
        sharpness: SHARP.body,
      });
    }
  }

  // ── Pass 10: Lightning bolts ──────────────────────────────────────────────
  // High-volume bars emit jagged electric bolts. Low base opacity — the sparkle
  // system amplifies them into blazing flashes during replay.

  const colorBoltCore  = new THREE.Color(0.7, 0.85, 1.0);   // blue-white core
  const colorBoltOuter = new THREE.Color(0.3, 0.5, 0.9);    // electric blue
  const colorBoltHot   = new THREE.Color(1.0, 0.95, 0.8);   // near-white hotspot

  // Determine volume threshold: top 25% of bars get lightning
  const sortedVols = barVolNorms.slice().sort((a, b) => a - b);
  const lightningThreshold = sortedVols[Math.floor(n * 0.75)] || 0.5;

  for (let i = 0; i < n; i++) {
    _barIdx = i;
    const vn = barVolNorms[i];
    if (vn < lightningThreshold) continue;

    const p = points[i];
    const t = i / (n - 1);
    const x = (t - 0.5) * sceneWidth;
    const yClose = ((p.close - priceMid) / priceRange) * sceneHeight;
    const yHigh  = ((p.high  - priceMid) / priceRange) * sceneHeight;
    const yLow   = ((p.low   - priceMid) / priceRange) * sceneHeight;
    const volIntensity = rollingVol[i] / maxRollingVol;

    // Intensity 0-1 within the lightning-eligible range
    const intensity = (vn - lightningThreshold) / (1.0 - lightningThreshold + 0.001);

    // Number of bolts: 1-4 based on volume
    const boltCount = 1 + Math.floor(intensity * 3);

    for (let b = 0; b < boltCount; b++) {
      // Bolt origin: close price with slight scatter
      let bx = x + gaussRand() * 0.3;
      let by = yClose + gaussRand() * 0.3;
      let bz = gaussRand() * 1.0;

      // Bolt direction: radial outward with bias toward Y extremes
      const boltAngle = Math.random() * Math.PI * 2;
      const yBias = (Math.random() > 0.5 ? 1 : -1) * (0.3 + Math.random() * 0.7);
      let dx = Math.cos(boltAngle) * 0.4;
      let dy = yBias * 0.5;
      let dz = Math.sin(boltAngle) * 0.6;

      // Bolt length: 6-18 segments based on intensity
      const segments = 6 + Math.floor(intensity * 12 + volIntensity * 6);
      const stepLen = (2.5 + intensity * 4.0) / segments;

      // Main bolt
      for (let s = 0; s < segments; s++) {
        const progress = s / segments;

        // Jagged: sharp random direction changes
        dx += (Math.random() - 0.5) * 1.2;
        dy += (Math.random() - 0.5) * 0.8 + yBias * 0.1;
        dz += (Math.random() - 0.5) * 1.0;

        // Dampen to prevent bolts from flying too far
        const len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
        dx = (dx / len) * stepLen;
        dy = (dy / len) * stepLen;
        dz = (dz / len) * stepLen;

        bx += dx;
        by += dy;
        bz += dz;

        const fade = 1.0 - progress * 0.6;
        const isBright = Math.random() < 0.3; // occasional bright nodes

        pushSplat({
          x: bx, y: by, z: bz,
          size: (0.25 + Math.random() * 0.4) * (isBright ? 2.5 : 1.0),
          opacity: (0.015 + intensity * 0.025) * fade,
          color: isBright
            ? colorBoltHot.clone().lerp(colorBoltCore, Math.random() * 0.3)
            : colorBoltCore.clone().lerp(colorBoltOuter, progress),
          sharpness: SHARP.lightning,
          strikePhase: 0.05 + progress * 0.9,  // 0.05 (root) → 0.95 (tip)
        });

        // Branch: fork off at random points (more likely with higher intensity)
        if (Math.random() < 0.15 + intensity * 0.2) {
          let fx = bx, fy = by, fz = bz;
          let fdx = dx + (Math.random() - 0.5) * 1.5;
          let fdy = dy + (Math.random() - 0.5) * 1.0;
          let fdz = dz + (Math.random() - 0.5) * 1.5;

          const branchLen = 3 + Math.floor(Math.random() * 6 * intensity);
          for (let bs = 0; bs < branchLen; bs++) {
            fdx += (Math.random() - 0.5) * 0.8;
            fdy += (Math.random() - 0.5) * 0.6;
            fdz += (Math.random() - 0.5) * 0.8;
            const flen = Math.sqrt(fdx * fdx + fdy * fdy + fdz * fdz) || 1;
            fdx = (fdx / flen) * stepLen * 0.7;
            fdy = (fdy / flen) * stepLen * 0.7;
            fdz = (fdz / flen) * stepLen * 0.7;

            fx += fdx;
            fy += fdy;
            fz += fdz;

            const bFade = fade * (1.0 - bs / branchLen);
            const branchPhase = 0.05 + progress * 0.9 + (bs / branchLen) * 0.1;
            pushSplat({
              x: fx, y: fy, z: fz,
              size: 0.15 + Math.random() * 0.3,
              opacity: (0.01 + intensity * 0.018) * bFade,
              color: colorBoltOuter.clone().lerp(colorBoltCore, Math.random() * 0.4),
              sharpness: SHARP.lightning,
              strikePhase: Math.min(branchPhase, 0.99),
            });
          }
        }
      }

      // Bright origin flash at bolt root
      pushSplat({
        x: x + gaussRand() * 0.15,
        y: yClose + gaussRand() * 0.15,
        z: gaussRand() * 0.3,
        size: 0.6 + intensity * 1.2,
        opacity: 0.025 + intensity * 0.035,
        color: colorBoltHot.clone(),
        sharpness: SHARP.core,
        strikePhase: 0.02,  // fires at the very start of the strike
      });
    }
  }

  // ── Build and add mesh ─────────────────────────────────────────────────────

  // Remove old meshes
  for (const m of currentMeshes) {
    scene.remove(m);
    m.geometry.dispose();
    m.material.dispose();
  }
  currentMeshes = [];

  totalBars = n;

  const mesh = buildMeshFromSplats(splats);
  scene.add(mesh);
  currentMeshes.push(mesh);

  // Enable replay button
  const replayBtn = document.getElementById("replay-btn");
  if (replayBtn) replayBtn.disabled = false;

  console.log(`Created ${splats.length} splats for ${stockData.ticker}`);
}

// ── Prediction layer rendering ───────────────────────────────────────────────

function buildPredictionSplats(predData, stockData) {
  if (!lastLayout || !predData.predictions || predData.predictions.length === 0) return;

  const { n, priceRange, priceMid } = lastLayout;
  const preds = predData.predictions;
  const sceneWidth = 22;
  const sceneHeight = 12;

  // Prediction starts after a visible gap from historical data
  const xStep = sceneWidth / n;
  const xGap = xStep * 2.5;  // visible gap between historical and prediction
  const xStart = 0.5 * sceneWidth + xGap;

  // Prediction palette — saturated teal/cyan for up, warm orange for down
  const predUp     = new THREE.Color(0.1, 0.85, 0.65);  // saturated teal-green
  const predDown   = new THREE.Color(0.85, 0.35, 0.1);  // saturated amber-orange
  const predNeutral = new THREE.Color(0.15, 0.4, 0.45); // dark teal-gray
  const predGlow   = new THREE.Color(0.3, 0.95, 0.85);  // bright cyan glow
  const predBound  = new THREE.Color(0.1, 0.25, 0.35);  // dark teal for uncertainty

  const splats = [];

  // All prediction splats are always visible (barIndex = -1)
  function pushSplat(s) {
    s.barIndex = -1;
    splats.push(s);
  }

  for (let i = 0; i < preds.length; i++) {
    const pred = preds[i];
    const x = xStart + (i + 0.5) * xStep;

    const yClose = ((pred.predicted_close - priceMid) / priceRange) * sceneHeight;
    const yHigh  = ((pred.predicted_high  - priceMid) / priceRange) * sceneHeight;
    const yLow   = ((pred.predicted_low   - priceMid) / priceRange) * sceneHeight;
    const yUpper = ((pred.upper_bound     - priceMid) / priceRange) * sceneHeight;
    const yLower = ((pred.lower_bound     - priceMid) / priceRange) * sceneHeight;

    const confidence = pred.confidence;
    const ret = pred.predicted_return;

    // Color based on predicted direction
    let color;
    if (ret > 0.001) {
      color = predNeutral.clone().lerp(predUp, Math.min(Math.abs(ret) * 50, 1));
    } else if (ret < -0.001) {
      color = predNeutral.clone().lerp(predDown, Math.min(Math.abs(ret) * 50, 1));
    } else {
      color = predNeutral.clone();
    }

    // Confidence affects opacity and size — low confidence = more diffuse, ghostly
    const confScale = 0.3 + confidence * 0.7;

    // Core prediction cloud — dreamy, soft
    const zThickness = 3.0 + (1.0 - confidence) * 5.0; // wider Z spread as confidence drops
    const vertSteps = 4 + Math.floor(confidence * 4);
    const zLayers = 3 + Math.floor(confidence * 3);

    for (let v = 0; v < vertSteps; v++) {
      const yFrac = v / (vertSteps - 1);
      const y = yLow + (yHigh - yLow) * yFrac;

      for (let zl = 0; zl < zLayers; zl++) {
        const z = ((zl / (zLayers - 1)) - 0.5) * zThickness + gaussRand() * 0.8;
        const zFalloff = Math.exp(-(z * z) / (zThickness * zThickness) * 2);

        pushSplat({
          x: x + gaussRand() * 0.5,
          y: y + gaussRand() * 0.3,
          z,
          size: 1.2 + Math.random() * 1.5 + (1.0 - confidence) * 1.5,
          opacity: (0.015 + confidence * 0.025) * zFalloff * confScale,
          color: color.clone().lerp(predGlow, zFalloff * 0.15),
          sharpness: SHARP.prediction,
        });
      }
    }

    // Predicted close — slightly sharper core
    for (let c = 0; c < 3; c++) {
      pushSplat({
        x: x + gaussRand() * 0.2,
        y: yClose + gaussRand() * 0.2,
        z: gaussRand() * 1.0,
        size: 1.0 + Math.random() * 1.0,
        opacity: 0.025 * confScale,
        color: color.clone().lerp(predGlow, 0.3),
        sharpness: SHARP.predEdge,
      });
    }

    // Confidence interval bounds — membrane-like edges showing uncertainty range
    const boundSplats = 3 + Math.floor((1.0 - confidence) * 4);
    for (let b = 0; b < boundSplats; b++) {
      // Upper bound
      pushSplat({
        x: x + gaussRand() * 0.4,
        y: yUpper + gaussRand() * 0.2,
        z: gaussRand() * zThickness * 0.4,
        size: 0.6 + Math.random() * 1.2,
        opacity: 0.02 * confScale,
        color: predBound.clone().lerp(color, 0.2),
        sharpness: SHARP.predEdge,
      });
      // Lower bound
      pushSplat({
        x: x + gaussRand() * 0.4,
        y: yLower + gaussRand() * 0.2,
        z: gaussRand() * zThickness * 0.4,
        size: 0.6 + Math.random() * 1.2,
        opacity: 0.02 * confScale,
        color: predBound.clone().lerp(color, 0.2),
        sharpness: SHARP.predEdge,
      });
    }

    // Ambient prediction fog — gets more diffuse as confidence drops
    const fogCount = 3 + Math.floor((1.0 - confidence) * 6);
    for (let f = 0; f < fogCount; f++) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = (2.0 + (1.0 - confidence) * 4.0) * Math.cbrt(Math.random());

      pushSplat({
        x: x + r * Math.sin(phi) * Math.cos(theta),
        y: yClose + r * Math.sin(phi) * Math.sin(theta),
        z: r * Math.cos(phi),
        size: 2.0 + Math.random() * 3.5,
        opacity: 0.003 + Math.random() * 0.008,
        color: color.clone().lerp(new THREE.Color(0.08, 0.12, 0.18), 0.5),
        sharpness: SHARP.fog,
      });
    }
  }

  // Divider wall — vertical curtain of splats marking the boundary
  if (stockData && stockData.data.length > 0) {
    const dividerX = 0.5 * sceneWidth + xGap * 0.5; // center of the gap
    const dividerColor = new THREE.Color(0.15, 0.5, 0.55); // teal-tinged divider

    // Vertical line of sharp membrane splats
    for (let d = 0; d < 30; d++) {
      const yPos = (Math.random() - 0.5) * sceneHeight * 1.4;
      const zPos = gaussRand() * 3.0;
      pushSplat({
        x: dividerX + gaussRand() * 0.1,
        y: yPos,
        z: zPos,
        size: 0.3 + Math.random() * 0.5,
        opacity: 0.025 + Math.random() * 0.015,
        color: dividerColor.clone().multiplyScalar(0.6 + Math.random() * 0.4),
        sharpness: SHARP.membrane,
      });
    }

    // Soft glow around divider
    for (let d = 0; d < 12; d++) {
      const yPos = (Math.random() - 0.5) * sceneHeight * 1.2;
      pushSplat({
        x: dividerX + gaussRand() * 0.5,
        y: yPos,
        z: gaussRand() * 4.0,
        size: 1.5 + Math.random() * 2.5,
        opacity: 0.006 + Math.random() * 0.008,
        color: dividerColor.clone(),
        sharpness: SHARP.fog,
      });
    }
  }

  const mesh = buildMeshFromSplats(splats);
  scene.add(mesh);
  currentMeshes.push(mesh);

  console.log(`Created ${splats.length} prediction splats (R²: ${predData.model_r2})`);
}

// ── Data fetching ────────────────────────────────────────────────────────────

const tickerInput   = document.getElementById("ticker-input");
const periodSelect  = document.getElementById("period-select");
const loadBtn       = document.getElementById("load-btn");
const tickerLabel   = document.getElementById("ticker-label");
const statusLabel   = document.getElementById("status-label");
const intervalBtns  = document.querySelectorAll(".interval-btn");

let lastStockData = null;
let currentInterval = "1d";
let replayActive = false;

// Interval button handling
const INTERVAL_PERIODS = {
  "1m":  ["1d", "1d", "5d"],
  "5m":  ["5d", "1d", "5d"],
  "30m": ["30d", "5d", "30d", "60d"],
  "4h":  ["60d", "30d", "60d"],
  "1d":  ["1y", "6mo", "1y", "2y", "5y"],
};

intervalBtns.forEach(btn => {
  btn.addEventListener("click", () => {
    intervalBtns.forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentInterval = btn.dataset.interval;

    // Update period selector to match interval
    const defaultPeriod = btn.dataset.period;
    periodSelect.value = defaultPeriod;

    // Auto-load
    loadStock();
  });
});

function barLabel(interval) {
  const labels = { "1m": "bars", "5m": "bars", "30m": "bars", "4h": "bars", "1d": "days" };
  return labels[interval] || "bars";
}

async function loadStock() {
  const ticker = tickerInput.value.trim().toUpperCase();
  const period = periodSelect.value;
  const interval = currentInterval;
  if (!ticker) return;

  // Stop any running replay
  if (replayActive && typeof stopReplay === "function") stopReplay();

  statusLabel.textContent = "Summoning data...";
  loadBtn.disabled = true;

  try {
    const res = await fetch(`/api/stock?ticker=${ticker}&period=${period}&interval=${interval}`);
    const data = await res.json();

    if (data.error) {
      statusLabel.textContent = data.error;
      return;
    }

    lastStockData = data;
    tickerLabel.textContent = `${data.ticker} ${interval.toUpperCase()}`;
    statusLabel.textContent = `${data.count} ${barLabel(interval)} · ${data.period} · loading predictions...`;
    buildSplats(data);

    // Fetch predictions (use 2y daily data regardless of display interval)
    loadPredictions(ticker);
  } catch (err) {
    statusLabel.textContent = "Failed to fetch data";
    console.error(err);
  } finally {
    loadBtn.disabled = false;
  }
}

async function loadPredictions(ticker) {
  try {
    const res = await fetch(`/api/predict?ticker=${ticker}&days=30`);
    const predData = await res.json();

    if (predData.error) {
      const lbl = barLabel(currentInterval);
      statusLabel.textContent = `${lastStockData.count} ${lbl} · ${lastStockData.period} · prediction failed`;
      console.warn("Prediction error:", predData.error);
      return;
    }

    buildPredictionSplats(predData, lastStockData);

    const lbl = barLabel(currentInterval);
    const dir = predData.predictions[0].predicted_return >= 0 ? "+" : "";
    statusLabel.textContent =
      `${lastStockData.count} ${lbl} · ${lastStockData.period} · ` +
      `XGBoost R²: ${predData.model_r2.toFixed(3)} · ` +
      `next: ${dir}${(predData.predictions[0].predicted_return * 100).toFixed(2)}%`;
  } catch (err) {
    const lbl = barLabel(currentInterval);
    statusLabel.textContent = `${lastStockData.count} ${lbl} · ${lastStockData.period}`;
    console.error("Prediction fetch failed:", err);
  }
}

loadBtn.addEventListener("click", loadStock);
tickerInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") loadStock();
});

// ── Replay animation ─────────────────────────────────────────────────────────

const replayBtn     = document.getElementById("replay-btn");
const replayBar     = document.getElementById("replay-bar");
const replayProgress = document.getElementById("replay-progress");
const replayTime    = document.getElementById("replay-time");

let replayRafId = null;

function stopReplay() {
  replayActive = false;
  if (replayRafId) cancelAnimationFrame(replayRafId);
  replayRafId = null;
  replayBtn.classList.remove("playing");
  replayBtn.textContent = "Replay";
  replayBar.style.display = "none";

  // Show all bars
  for (const m of currentMeshes) {
    m.material.uniforms.uMaxBar.value = 99999.0;
  }
}

function startReplay() {
  if (!lastStockData || totalBars === 0) return;

  if (replayActive) {
    stopReplay();
    return;
  }

  replayActive = true;
  replayBtn.classList.add("playing");
  replayBtn.textContent = "Stop";
  replayBar.style.display = "flex";

  const dates = lastStockData.data.map(d => d.date);
  const duration = 45000; // 45 seconds
  const startTime = performance.now();

  function tick() {
    if (!replayActive) return;

    const elapsed = performance.now() - startTime;
    const progress = Math.min(elapsed / duration, 1.0);
    const currentBar = progress * (totalBars - 1);

    // Update all historical meshes
    for (const m of currentMeshes) {
      m.material.uniforms.uMaxBar.value = currentBar;
    }

    // Update progress bar
    replayProgress.style.setProperty("--progress", `${progress * 100}%`);

    // Update time label
    const barIdx = Math.min(Math.floor(currentBar), totalBars - 1);
    if (dates[barIdx]) {
      replayTime.textContent = `${dates[barIdx]} (${barIdx + 1}/${totalBars})`;
    }

    if (progress < 1.0) {
      replayRafId = requestAnimationFrame(tick);
    } else {
      // Replay complete — show all
      stopReplay();
    }
  }

  replayRafId = requestAnimationFrame(tick);
}

replayBtn.addEventListener("click", startReplay);

// ── Axis indicator (bottom-left corner) ──────────────────────────────────────

const axisScene = new THREE.Scene();
const axisSize = 150;
const axisCamera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
axisCamera.position.set(0, 0, 3.5);
axisCamera.lookAt(0, 0, 0);

function makeAxisLine(dir, color) {
  const mat = new THREE.LineBasicMaterial({ color });
  const pts = [new THREE.Vector3(0, 0, 0), dir.clone().multiplyScalar(1.0)];
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  return new THREE.Line(geo, mat);
}

function makeAxisLabel(text, position, color) {
  const cvs = document.createElement("canvas");
  cvs.width = 64;
  cvs.height = 64;
  const ctx = cvs.getContext("2d");
  ctx.fillStyle = color;
  ctx.font = "bold 48px Courier New";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 32, 32);

  const tex = new THREE.CanvasTexture(cvs);
  const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.position.copy(position);
  sprite.scale.set(0.4, 0.4, 1);
  return sprite;
}

// X = Time (red), Y = Price (green), Z = Volume/Depth (blue)
const axisGroup = new THREE.Group();
axisGroup.add(makeAxisLine(new THREE.Vector3(1, 0, 0), 0xff4444));
axisGroup.add(makeAxisLine(new THREE.Vector3(0, 1, 0), 0x44ff44));
axisGroup.add(makeAxisLine(new THREE.Vector3(0, 0, 1), 0x4488ff));

axisGroup.add(makeAxisLabel("T", new THREE.Vector3(1.3, 0, 0), "#ff6666"));
axisGroup.add(makeAxisLabel("P", new THREE.Vector3(0, 1.3, 0), "#66ff66"));
axisGroup.add(makeAxisLabel("V", new THREE.Vector3(0, 0, 1.3), "#6699ff"));

axisScene.add(axisGroup);

// ── Effects slider panel ──────────────────────────────────────────────────────

const fxToggle = document.getElementById("fx-toggle");
const fxPanel  = document.getElementById("fx-panel");

if (fxToggle && fxPanel) {
  fxToggle.addEventListener("click", () => {
    const open = fxPanel.classList.toggle("open");
    fxToggle.textContent = open ? "Effects ▾" : "Effects ▸";
  });

  function wireSlider(id, callback) {
    const slider = document.getElementById(id);
    if (!slider) return;
    const valSpan = slider.parentElement.querySelector(".fx-val");
    slider.addEventListener("input", () => {
      const v = parseFloat(slider.value);
      if (valSpan) valSpan.textContent = v.toFixed(2);
      callback(v);
    });
  }

  wireSlider("fx-bloom-strength", v => { bloomPass.strength = v; });
  wireSlider("fx-bloom-radius",   v => { bloomPass.radius = v; });
  wireSlider("fx-bloom-threshold", v => { bloomPass.threshold = v; });
  wireSlider("fx-opacity", v => {
    for (const m of currentMeshes) m.material.uniforms.uOpacityMult.value = v;
  });
  wireSlider("fx-splat-scale", v => {
    for (const m of currentMeshes) m.material.uniforms.uScaleMult.value = v;
  });
  wireSlider("fx-auto-rotate", v => { controls.autoRotateSpeed = v; });
}

// ── Render loop ──────────────────────────────────────────────────────────────

function animate() {
  requestAnimationFrame(animate);
  controls.update();

  // Update uniforms on all meshes
  const t = performance.now() * 0.001;
  const opSlider = document.getElementById("fx-opacity");
  const scSlider = document.getElementById("fx-splat-scale");
  const opVal = opSlider ? parseFloat(opSlider.value) : 1.0;
  const scVal = scSlider ? parseFloat(scSlider.value) : 1.0;
  for (const m of currentMeshes) {
    const u = m.material.uniforms;
    if (u.uTime) u.uTime.value = t;
    if (u.uOpacityMult) u.uOpacityMult.value = opVal;
    if (u.uScaleMult) u.uScaleMult.value = scVal;
  }

  // Main scene with bloom post-processing
  renderer.setViewport(0, 0, window.innerWidth, window.innerHeight);
  renderer.setScissorTest(false);
  composer.render();

  // Axis indicator — render on top without bloom
  renderer.autoClear = false;
  axisGroup.quaternion.copy(camera.quaternion).invert();

  renderer.setViewport(16, 16, axisSize, axisSize);
  renderer.setScissor(16, 16, axisSize, axisSize);
  renderer.setScissorTest(true);
  renderer.clearDepth();
  renderer.render(axisScene, axisCamera);
  renderer.setScissorTest(false);
}

animate();

// Auto-load default ticker
loadStock();
