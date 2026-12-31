/**
 * Pure GLSL ES 3.00 (#version 300 es) shader suite for Babyl Engine — Stage 2 (2A + 2B).
 *
 * Guardrails enforced across every shader:
 * - #version 300 es strictly on line 1 (zero WebGL 1 syntax bleed)
 * - precision mediump float / int in fragment shaders; explicit highp on uTime,
 *   uWorldOrigin, world positions, noise coordinates, and flow/reflection UVs
 * - Every float literal carries a decimal point (no implicit int-to-float casts)
 * - NaN-safe pow(max(x, 0.0001), p) and + 1e-5 epsilons on fwidth / length / normalize
 * - Faceted terrain normals via dFdx/dFdy (position-only terrain VBO, 12 bytes/vert)
 * - Opaque foliage ribbons (ZERO discard) with wind sway, root darkening, distance scale-cull, and SSS
 * - Optional linear HDR output (uOutputLinear) for RGBA16F + POST ACES pass with seamless fallback
 */

const FRAME_GLOBALS_UBO = /* glsl */ `
layout(std140) uniform FrameGlobals {
  highp mat4 uViewProj;
  highp vec4 uWorldOriginAndTime;   // .xyz = uWorldOriginOffset, .w = highp uTime
  highp vec4 uPlayerLocalAndStep;   // .xyz = uPlayerLocalPos,    .w = uStepHeight
  highp vec4 uCameraPosAndExposure; // .xyz = uCameraPos,         .w = uExposure
  highp vec4 uSunDirAndIntensity;   // .xyz = uSunDir,            .w = uSunIntensity
  highp vec4 uFogColorAndDensity;   // .xyz = uFogColor,          .w = uFogDensity
};
`;

const SHARED_GLSL_INST_HASH = /* glsl */ `
highp float instHash2(highp vec2 p) {
  highp vec2 hp = fract(p * vec2(0.1031, 0.1030));
  hp += dot(hp, hp.yx + 33.33);
  return fract((hp.x + hp.y) * hp.x);
}
`;

const SHARED_GLSL_COMMON = /* glsl */ `
vec3 acesFilm(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Lightweight Interleaved Gradient Noise (Jimenez) for ultra-cheap banding suppression
float ign(highp vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec3 finalizeOutput(vec3 linearColor, float exposure, int outputLinear, highp vec2 fragCoord) {
  vec3 exposed = max(linearColor, vec3(0.0)) * exposure;
  if (outputLinear == 1) {
    return clamp(exposed, vec3(0.0), vec3(16.0));
  }
  vec3 mapped = acesFilm(exposed * 0.96);
  float dither = (ign(fragCoord) - 0.5) * (3.0 / 255.0);
  vec3 srgb = pow(max(mapped, vec3(0.0001)), vec3(1.0 / 2.2)) + vec3(dither);
  return clamp(srgb, 0.0, 1.0);
}

highp float hash2(highp vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float valueNoise(highp vec2 p) {
  highp vec2 i = floor(p);
  highp vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  highp float a = hash2(i);
  highp float b = hash2(i + vec2(1.0, 0.0));
  highp float c = hash2(i + vec2(0.0, 1.0));
  highp float d = hash2(i + vec2(1.0, 1.0));
  return float(mix(mix(a, b, f.x), mix(c, d, f.x), f.y));
}

float turbulence3(highp vec2 p) {
  float sum = 0.0;
  float amp = 0.5;
  highp float freq = 1.0;
  for (int i = 0; i < 3; i++) {
    sum += valueNoise(p * freq) * amp;
    freq *= 2.07;
    amp *= 0.48;
  }
  return sum / 0.8696;
}

vec3 applyUnravelDesat(vec3 col, float amt) {
  if (amt <= 0.001) return col;
  float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
  vec3 mono = vec3(luma * 0.94 + 0.015);
  return mix(col, mono, clamp(amt, 0.0, 1.0));
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 1. SKY SHADER (3-stop coupled palette + sun disc + stratus clouds)
 * ────────────────────────────────────────────────────────────────────────── */
export const SKY_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

out highp vec2 vUv;

void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 1.0, 1.0);
}
`;

export const SKY_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec2 vUv;

${FRAME_GLOBALS_UBO}
uniform highp mat4 uInvViewProj;
uniform mediump vec3 uSunColor;
uniform mediump vec3 uSkyHorizon;
uniform mediump vec3 uSkyMid;
uniform mediump vec3 uSkyZenith;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  highp vec4 ndc = vec4(vUv * 2.0 - 1.0, 1.0, 1.0);
  highp vec4 worldFar = uInvViewProj * ndc;
  highp vec3 rawDir = worldFar.xyz / (worldFar.w + 1e-5);
  vec3 dir = vec3(rawDir / (length(rawDir) + 1e-5));

  float elev = clamp(dir.y, -0.25, 1.0);
  vec3 L = normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0));

  // Coupled 3-stop sky gradient
  float absElev = abs(elev);
  vec3 skyCol = mix(uSkyHorizon, uSkyMid, smoothstep(0.0, 0.22, absElev));
  skyCol = mix(skyCol, uSkyZenith, smoothstep(0.18, 0.78, absElev));

  // Soft horizon haze lift below y=0 for planar mirror reflection bounce
  float belowFade = smoothstep(0.0, -0.18, elev);
  skyCol = mix(skyCol, uSkyHorizon * 0.88, belowFade);

  // Directional bleached sun disc + restrained atmospheric halo
  float sunCos = max(dot(dir, L), 0.0);
  float halo = pow(max(sunCos, 0.0001), 10.0) * 0.36;
  float tightGlow = pow(max(sunCos, 0.0001), 96.0) * 0.72;
  float disc = smoothstep(0.9985, 0.99935, sunCos) * 2.8;
  skyCol += uSunColor * (halo + tightGlow + disc);

  // Drifting high-altitude stratus bands in highp UVs
  if (absElev > 0.015) {
    highp vec2 skyUv = vec2(dir.xz) / float(absElev + 0.24);
    float band = turbulence3(skyUv * 0.42 + vec2(uWorldOriginAndTime.w * 0.004, -1.7));
    float stratus = smoothstep(0.44, 0.86, band)
      * smoothstep(0.02, 0.14, absElev)
      * (1.0 - smoothstep(0.36, 0.78, absElev));
    skyCol *= 1.0 - stratus * 0.14;
  }

  skyCol = applyUnravelDesat(skyCol, uUnravelFactor);
  fragColor = vec4(finalizeOutput(skyCol, float(uCameraPosAndExposure.w), uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 2. TERRAIN SHADER (hybrid smooth/faceted normals, wet-rim shore, far LOD)
 * ────────────────────────────────────────────────────────────────────────── */
export const TERRAIN_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;

${FRAME_GLOBALS_UBO}
uniform highp vec3 uChunkLocalOrigin;

out highp vec3 vLocalPos;
out highp vec3 vWorldPos;
out mediump vec3 vSmoothNormal;
out mediump vec2 vFogData; // x = two-layer mist fogFactor, y = directional sun Mie glow

void main() {
  highp vec3 uCamPos = uCameraPosAndExposure.xyz;
  highp float uStepH = uPlayerLocalAndStep.w;
  highp float uFogDens = uFogColorAndDensity.w;
  highp vec3 localPos = aPosition + uChunkLocalOrigin;

  // Attenuate high-frequency vertex detail past 220m using continuous beveled quantization (no half-step crawl)
  highp float distToCam = length(localPos - uCamPos);
  float farSmooth = smoothstep(220.0, 460.0, float(distToCam));
  highp float scaledY = aPosition.y / uStepH;
  highp float baseStep = floor(scaledY);
  float bevelFrac = smoothstep(0.28, 0.72, float(scaledY - baseStep));
  float steppedMacro = float(baseStep + bevelFrac) * float(uStepH);
  float elevMask = smoothstep(0.85, 2.2, aPosition.y);
  float skirtGuard = smoothstep(-5.5, -3.5, aPosition.y);
  localPos.y = mix(localPos.y, steppedMacro, farSmooth * 0.28 * elevMask * skirtGuard);

  highp vec3 worldPos = localPos + uWorldOriginAndTime.xyz;
  vLocalPos = localPos;
  vWorldPos = worldPos;
  vSmoothNormal = normalize(aNormal + vec3(0.0, 1e-5, 0.0));

  // Vertex-driven two-layer height mist + directional sun Mie glow
  vec3 rayDir = vec3((localPos - uCamPos) / (distToCam + 1e-5));
  float distFog = 1.0 - exp(-pow(max(float(distToCam * uFogDens), 0.0001), 1.65));
  float heightMist = exp(-max(float(worldPos.y), 0.0) * 0.18) * (1.0 - exp(-float(distToCam) * 0.006)) * 0.36;
  float fogFactor = clamp(max(distFog, distFog * 0.85 + heightMist), 0.0, 1.0);
  float mieGlow = pow(max(dot(rayDir, normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0))), 0.0001), 6.0);
  vFogData = vec2(fogFactor, mieGlow);

  gl_Position = uViewProj * vec4(localPos, 1.0);
}
`;

export const TERRAIN_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in highp vec3 vWorldPos;
in mediump vec3 vSmoothNormal;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform highp vec2 uPulseOriginXZ;
uniform highp float uPulseRadius;
uniform mediump float uPulseStrength;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  vec3 uSunDir = vec3(uSunDirAndIntensity.xyz);
  float uSunIntensity = float(uSunDirAndIntensity.w);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  highp float uStepHeight = uPlayerLocalAndStep.w;
  highp vec3 uPlayerLocalPos = uPlayerLocalAndStep.xyz;
  float uExposure = float(uCameraPosAndExposure.w);

  // Hybrid normals: smooth analytical normals on gentle slopes (y > 0.72),
  // crisp screen-space dFdx/dFdy faceted normals only on steep quantized cliffs (y <= 0.72)
  vec3 smoothN = vec3(vSmoothNormal / (length(vSmoothNormal) + 1e-5));
  highp vec3 dpx = dFdx(vWorldPos);
  highp vec3 dpy = dFdy(vWorldPos);
  highp vec3 crossN = cross(dpx, dpy);
  vec3 flatN = vec3(crossN / (length(crossN) + 1e-5));
  if (dot(flatN, flatN) < 0.01) {
    flatN = smoothN;
  }
  float gentleMask = smoothstep(0.68, 0.76, smoothN.y);
  vec3 N = normalize(mix(flatN, smoothN, gentleMask) + vec3(0.0, 1e-5, 0.0));

  highp vec3 viewVec = uCameraPos - vLocalPos;
  highp float viewDist = length(viewVec);
  vec3 V = vec3(viewVec / (viewDist + 1e-5));
  vec3 L = normalize(uSunDir + vec3(0.0, 1e-5, 0.0));
  vec3 H = normalize(L + V + vec3(0.0, 1e-5, 0.0));

  // World-space brutalist concrete micro-grain in highp coords
  float g1 = valueNoise(vWorldPos.xz * 0.24);
  float g2 = valueNoise(vWorldPos.xz * 1.15);
  float microGrain = (g1 * 0.65 + g2 * 0.35) - 0.5;

  // Desaturated palette: Sunlit Concrete/Salt #DCD8D0 vs bruised petrol-slate strata
  vec3 chalkAlbedo = vec3(0.71, 0.68, 0.62); // linear approximation of #DCD8D0
  vec3 cliffAlbedo = vec3(0.10, 0.115, 0.14); // cool slate strata
  vec3 lichenSage = vec3(0.105, 0.128, 0.095); // linear #5A6356 Dried Lichen Sage
  vec3 saltBasin = vec3(0.62, 0.60, 0.56);

  float slope = 1.0 - clamp(N.y, 0.0, 1.0);
  float elevNorm = clamp(float(vWorldPos.y) / 24.0, -0.35, 1.0);
  float cliffMask = 1.0 - smoothstep(0.55, 0.88, clamp(N.y, 0.0, 1.0));
  vec3 baseAlbedo = mix(chalkAlbedo, cliffAlbedo, cliffMask);
  baseAlbedo = mix(baseAlbedo, saltBasin, (1.0 - smoothstep(0.02, 0.14, abs(float(vWorldPos.y)))) * 0.6);
  baseAlbedo *= mix(1.0, 1.08, max(0.0, elevNorm) * 0.45);
  baseAlbedo *= mix(1.0, 0.36, smoothstep(-0.3, -3.5, float(vWorldPos.y)));
  // 1-line ALU cliff strata on steep brutalist faces (zero multi-tap triplanar cost)
  float cliffStrata = sin(float(vWorldPos.y) * 5.2 + float(vWorldPos.x) * 0.15);
  baseAlbedo *= 1.0 + cliffStrata * 0.08 * smoothstep(0.18, 0.52, slope);
  baseAlbedo += vec3(microGrain * 0.04);

  // Dried Lichen Sage moss on upward terrace ledges (worldNormal.y > 0.75) modulated by 3-octave turbulence
  float mossTurb = turbulence3(vWorldPos.xz * 0.065 + vec2(3.1, -7.4));
  float mossDetail = turbulence3(vWorldPos.xz * 0.28 - vec2(11.2, 5.8));
  float mossMask = smoothstep(0.74, 0.88, N.y)
    * smoothstep(0.28, 1.15, float(vWorldPos.y))
    * smoothstep(0.36, 0.64, mossTurb * 0.72 + mossDetail * 0.28);
  baseAlbedo = mix(baseAlbedo, lichenSage * 0.88, mossMask * 0.92);

  // Wet-stone darkening & low-roughness sheen band from y = 0.0 to 0.45m
  float hWorld = float(vWorldPos.y);
  float wetBand = (1.0 - smoothstep(0.0, 0.45, max(0.0, hWorld))) * smoothstep(-0.14, 0.01, hWorld);
  float wetVar = 0.80 + 0.36 * valueNoise(vWorldPos.xz * 0.55 + vec2(2.3, -4.1));
  float wetFactor = clamp(wetBand * wetVar, 0.0, 1.0);
  // Respond crisply on gentle causeway embankments and steep island shores alike
  float bankSlope = smoothstep(0.005, 0.052, 1.0 - clamp(smoothN.y, 0.0, 1.0));
  baseAlbedo *= mix(1.0, 0.34, wetFactor * 0.90 * mix(0.28, 1.0, bankSlope));

  // Thin turbulence-broken shoreline foam/mineral line at abs(vWorldPos.y) < 0.06
  float shoreTurb = turbulence3(vWorldPos.xz * 1.15 + vec2(4.2, -1.9));
  float foamGrain = turbulence3(vWorldPos.xz * 2.9 - vec2(2.7, 6.1));
  float shoreDist = abs(hWorld) + (shoreTurb - 0.5) * 0.036;
  float foamLine = (1.0 - smoothstep(0.006, 0.06, shoreDist))
    * smoothstep(0.26, 0.68, foamGrain * 0.62 + shoreTurb * 0.38)
    * bankSlope
    * (1.0 - smoothstep(105.0, 225.0, float(viewDist)));
  baseAlbedo = mix(baseAlbedo, vec3(0.88, 0.87, 0.83), foamLine * 0.90);

  // Faint brutalist 32m surveyor joints etched into dead-flat plains
  highp vec2 flatCoord = vWorldPos.xz * 0.03125;
  highp vec2 flatFw = max(fwidth(flatCoord), vec2(0.0005));
  highp vec2 flatGrid = abs(fract(flatCoord - 0.5) - 0.5) / flatFw;
  float jointLine = 1.0 - float(min(min(flatGrid.x, flatGrid.y), 1.0));
  float isFlat = 1.0 - smoothstep(0.015, 0.09, slope);
  baseAlbedo -= vec3(jointLine * isFlat * 0.048);

  // Quantized terrace edge-wear highlight driven by screen-space derivatives
  highp float stepPhase = vWorldPos.y / uStepHeight;
  highp float terraceDist = abs(fract(stepPhase - 0.5) - 0.5);
  highp float fwStep = max(fwidth(stepPhase), 0.0012);
  float terraceEdge = 1.0 - smoothstep(0.0, float(fwStep * 2.1), float(terraceDist));

  highp float worldDeriv = length(dpx) + length(dpy) + 1e-5;
  highp float normalCurv = length(fwidth(N)) / worldDeriv;
  float ridgeWear = smoothstep(0.08, 0.44, float(normalCurv));
  float isElevated = smoothstep(0.18, 0.72, abs(hWorld));
  // Smooth distance fade suppresses distant fwidth() shimmer on mobile GPUs
  float edgeDistFade = 1.0 - smoothstep(45.0, 220.0, float(viewDist));
  float edgeWear = clamp((terraceEdge * 0.65 + ridgeWear * 0.78) * isElevated * edgeDistFade, 0.0, 1.0);

  // Crisp dark riser crease along terraced cliff bases
  float riserLip = (1.0 - smoothstep(0.0, 0.1, float(fract(stepPhase))))
    * isElevated * smoothstep(0.05, 0.28, slope);

  // Analytical radial contact shadow AO beneath uPlayerLocalPos
  highp vec2 dPlayer = vLocalPos.xz - uPlayerLocalPos.xz;
  float pDist = float(length(dPlayer));
  float pHeightDiff = max(0.0, float(uPlayerLocalPos.y - vLocalPos.y));
  float pHeightFade = clamp(1.0 - pHeightDiff * 0.18, 0.16, 1.0);
  float shadowCore = 1.0 - smoothstep(0.24, 0.68, pDist);
  float shadowPenumbra = 1.0 - smoothstep(0.32, 1.32, pDist);
  float playerShadow = (shadowCore * 0.44 + shadowPenumbra * 0.34) * pHeightFade;

  float aoFactor = 1.0 - clamp(playerShadow + riserLip * 0.34, 0.0, 0.88);

  // Coupled directional sun + cold petrol-slate ambient fill
  float NdotL = max(dot(N, L), 0.0);
  float directLight = smoothstep(0.0, 0.92, NdotL);
  vec3 hemiAmbient = max(uAmbientColor * mix(0.65, 1.32, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)), vec3(0.04));
  vec3 litColor = max(baseAlbedo, vec3(0.04)) * (hemiAmbient + uSunColor * directLight * uSunIntensity) * aoFactor;

  // Low-roughness specular sheen along wet-rim shoreline (y = 0.0..0.45m)
  float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 4.0);
  float wetSpec = pow(max(dot(N, H), 0.0001), 56.0) * wetFactor * (0.42 + 0.48 * directLight);
  litColor += uSunColor * (wetSpec * 0.65 + fresnel * wetFactor * 0.12 * bankSlope);

  // Exposed bone-chalk grazing rim along fractured concrete edges
  litColor += uSunColor * edgeWear * (0.14 + 0.26 * directLight + 0.20 * fresnel);

  // Phase 4 Causeway Pulse Wave (chalk & oxidized rust harmonic ring across stone paths)
  if (uPulseStrength > 0.001) {
    highp float pulseDist = length(vWorldPos.xz - uPulseOriginXZ);
    float ringDelta = float(abs(pulseDist - uPulseRadius));
    float mainRing = 1.0 - smoothstep(0.0, 5.5, ringDelta);
    float echoRing = (1.0 - smoothstep(0.0, 3.5, float(abs(pulseDist - max(0.0, uPulseRadius - 14.0))))) * 0.45;
    float causewayMask = smoothstep(0.04, 0.25, hWorld) * (1.0 - smoothstep(0.95, 1.85, hWorld)) * (1.0 - smoothstep(0.14, 0.34, slope));
    float pulseBand = (mainRing + echoRing) * causewayMask * uPulseStrength;
    vec3 pulseColor = mix(vec3(0.55, 0.23, 0.17), vec3(0.89, 0.87, 0.82), mainRing);
    litColor += pulseColor * pulseBand * 0.85;
  }

  // Interpolated vertex-driven height mist + directional sun Mie glow
  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.16);
  vec3 finalLinear = applyUnravelDesat(mix(litColor, horizonGlow, vFogData.x), uUnravelFactor);

  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 3. SOLID SHADER (Landmarks, oxidized rust accents, capsule, glider wings)
 * ────────────────────────────────────────────────────────────────────────── */
export const SOLID_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;

${FRAME_GLOBALS_UBO}
uniform mat4 uModel;
uniform mediump float uFogStrength;

out highp vec3 vLocalPos;
out highp vec3 vWorldPos;
out mediump vec3 vNormal;
out mediump vec2 vFogData;

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  highp float uFogDensity = uFogColorAndDensity.w;
  highp vec4 localPos4 = uModel * vec4(aPosition, 1.0);
  highp vec3 worldPos = localPos4.xyz + uWorldOriginAndTime.xyz;
  vLocalPos = localPos4.xyz;
  vWorldPos = worldPos;
  highp vec3 rn = mat3(uModel) * aNormal;
  vNormal = vec3(rn / (length(rn) + 1e-5));

  highp vec3 camToVert = localPos4.xyz - uCameraPos;
  highp float distToCam = length(camToVert);
  vec3 rayDir = vec3(camToVert / (distToCam + 1e-5));
  float distFog = 1.0 - exp(-pow(max(float(distToCam * uFogDensity) * uFogStrength, 0.0001), 1.65));
  float heightMist = exp(-max(float(worldPos.y), 0.0) * 0.18) * (1.0 - exp(-float(distToCam) * 0.006)) * 0.28 * uFogStrength;
  float fogFactor = clamp(max(distFog, distFog * 0.85 + heightMist), 0.0, 0.92);
  float mieGlow = pow(max(dot(rayDir, normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0))), 0.0001), 6.0);
  vFogData = vec2(fogFactor, mieGlow);

  gl_Position = uViewProj * localPos4;
}
`;

export const SOLID_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in highp vec3 vWorldPos;
in mediump vec3 vNormal;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump vec3 uAlbedo;
uniform mediump float uEdgeHighlight;
uniform mediump float uEmissive;
uniform highp float uClipY;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  vec3 uSunDir = vec3(uSunDirAndIntensity.xyz);
  float uSunIntensity = float(uSunDirAndIntensity.w);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  float uExposure = float(uCameraPosAndExposure.w);

  // Compute derivatives strictly before non-uniform discard for mobile TBDR safety
  vec3 N = vec3(vNormal / (length(vNormal) + 1e-5));
  highp float worldDeriv = length(fwidth(vLocalPos)) + 1e-5;
  highp float normalCurv = length(fwidth(N)) / worldDeriv;

  // Stage 2 Trap #2 fix: replace oblique clipping matrix with crisp height discard in 0.25x planar pass
  if (vWorldPos.y < uClipY) {
    discard;
  }

  highp vec3 viewVec = uCameraPos - vLocalPos;
  highp float viewDist = length(viewVec);
  vec3 V = vec3(viewVec / (viewDist + 1e-5));
  vec3 L = normalize(uSunDir + vec3(0.0, 1e-5, 0.0));

  float NdotL = max(dot(N, L), 0.0);
  float directLight = smoothstep(0.0, 0.94, NdotL);
  vec3 hemiAmbient = max(uAmbientColor * mix(0.55, 1.35, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)), vec3(0.04));

  // Subtle weathered concrete/rust variation in highp world space
  float stain = turbulence3(vWorldPos.xy * 0.35 + vWorldPos.zy * 0.35);
  vec3 surfAlbedo = uAlbedo * (0.86 + stain * 0.28);

  // Distance-consistent convex edge wear with smooth far-distance attenuation (zero shimmer)
  float solidEdgeFade = 1.0 - smoothstep(65.0, 260.0, float(viewDist));
  float normalEdge = smoothstep(0.18, 0.95, float(normalCurv)) * solidEdgeFade;
  float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 4.2);

  vec3 litColor = surfAlbedo * (hemiAmbient + uSunColor * directLight * uSunIntensity);
  litColor += uSunColor * normalEdge * uEdgeHighlight * (0.28 + 0.58 * directLight);
  litColor += uSunColor * fresnel * uEdgeHighlight * 0.18;
  litColor += uAlbedo * uEmissive;

  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.14);
  vec3 finalLinear = applyUnravelDesat(mix(litColor, horizonGlow, vFogData.x), uUnravelFactor);

  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 4. MIRROR FLATS WATER SHADER (0.25x planar reflection + ripples + Fresnel)
 * ────────────────────────────────────────────────────────────────────────── */
export const WATER_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;

${FRAME_GLOBALS_UBO}
uniform highp vec3 uCenterLocal;

out highp vec3 vLocalPos;
out highp vec3 vWorldPos;
out highp vec4 vClipPos;
out mediump vec2 vFogData;

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  highp float uFogDensity = uFogColorAndDensity.w;
  highp vec3 localPos = aPosition + uCenterLocal;
  highp vec3 worldPos = localPos + uWorldOriginAndTime.xyz;
  vLocalPos = localPos;
  vWorldPos = worldPos;
  vClipPos = uViewProj * vec4(localPos, 1.0);

  highp vec3 camToVert = localPos - uCameraPos;
  highp float distToCam = length(camToVert);
  vec3 rayDir = vec3(camToVert / (distToCam + 1e-5));
  float distFog = 1.0 - exp(-pow(max(float(distToCam * uFogDensity), 0.0001), 1.65));
  float heightMist = exp(-max(float(worldPos.y), 0.0) * 0.18) * (1.0 - exp(-float(distToCam) * 0.006)) * 0.36;
  float fogFactor = clamp(max(distFog, distFog * 0.85 + heightMist), 0.0, 1.0);
  float mieGlow = pow(max(dot(rayDir, normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0))), 0.0001), 6.0);
  vFogData = vec2(fogFactor, mieGlow);

  gl_Position = vClipPos;
}
`;

export const WATER_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in highp vec3 vWorldPos;
in highp vec4 vClipPos;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform sampler2D uReflectionTex;
uniform mediump vec3 uSunColor;
uniform mediump vec3 uWaterTint;
uniform mediump float uWaterCalm;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;
uniform int uHasReflection;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  vec3 uSunDir = vec3(uSunDirAndIntensity.xyz);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  highp float uTime = uWorldOriginAndTime.w;
  float uExposure = float(uCameraPosAndExposure.w);
  highp vec3 viewVec = uCameraPos - vLocalPos;
  highp float viewDist = length(viewVec);
  vec3 V = vec3(viewVec / (viewDist + 1e-5));
  vec3 L = normalize(uSunDir + vec3(0.0, 1e-5, 0.0));

  // Dual-layer highp flow ripples across shallow Mirror Flats
  highp vec2 flowUv1 = vWorldPos.xz * 0.14 + vec2(uTime * 0.025, uTime * 0.011);
  highp vec2 flowUv2 = vWorldPos.xz * 0.29 - vec2(uTime * 0.019, -uTime * 0.021);
  float r1 = valueNoise(flowUv1) - 0.5;
  float r2 = valueNoise(flowUv2) - 0.5;
  float rippleScale = max(0.0, 1.0 - clamp(uWaterCalm, 0.0, 1.0));
  vec2 ripple = vec2(r1 + r2 * 0.65, r2 - r1 * 0.65) * rippleScale;

  vec3 N = normalize(vec3(ripple.x * 0.045, 1.0, ripple.y * 0.045));
  float NdotV = max(dot(N, V), 0.0);
  float fresnel = (0.22 + 0.12 * clamp(uWaterCalm, 0.0, 1.0)) + 0.72 * pow(max(1.0 - NdotV, 0.0001), 3.6);

  vec3 reflCol = uFogColor * 0.72;
  if (uHasReflection == 1) {
    highp vec2 screenUv = (vClipPos.xy / (vClipPos.w + 1e-5)) * 0.5 + 0.5;
    highp vec2 reflUv = screenUv + ripple * 0.009;
    reflUv = clamp(reflUv, vec2(0.002), vec2(0.998));
    reflCol = texture(uReflectionTex, reflUv).rgb;
    // If planar pass was sRGB, approximate back to linear before mixing
    if (uOutputLinear == 0) {
      reflCol = pow(max(reflCol, vec3(0.0001)), vec3(2.2));
    }
  }

  // Broad solar glint streaking across wet mirror flats
  vec3 H = normalize(L + V + vec3(0.0, 1e-5, 0.0));
  float spec = pow(max(dot(N, H), 0.0001), 72.0) * 1.15;

  // Shallow pool masking via large organic basin noise so chalk salt shows around edges
  float poolMask = smoothstep(0.35, 0.52, turbulence3(vWorldPos.xz * 0.006 + vec2(17.3, -9.1)));
  vec3 saltEdge = mix(vec3(0.56, 0.54, 0.50), uWaterTint, 0.25);
  vec3 waterBody = mix(uWaterTint * 0.58, reflCol, clamp(fresnel, 0.0, 0.94));
  waterBody += uSunColor * spec;
  vec3 surfaceCol = mix(saltEdge, waterBody, poolMask);

  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.16);
  vec3 finalLinear = applyUnravelDesat(mix(surfaceCol, horizonGlow, vFogData.x), uUnravelFactor);

  // Use alpha blend to dissolve smoothly onto terrain edges
  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), poolMask * 0.92);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 5. INSTANCED FOLIAGE SHADER (Opaque 3-5 tri ribbons — ZERO discard!)
 * ────────────────────────────────────────────────────────────────────────── */
export const FOLIAGE_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

// Per-vertex base mesh attributes
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in float aLocalY; // normalized 0.0 (root) -> 1.0 (tip)

// Per-instance 16-byte compressed vec4: [localX, localY, localZ, floor(scale*256) + normYaw]
layout(location = 3) in vec4 aInstance;

${FRAME_GLOBALS_UBO}
uniform highp vec3 uChunkLocalOrigin;
uniform highp float uWindAmp;
uniform highp float uCullStart;
uniform highp float uCullEnd;

out highp vec3 vLocalPos;
out highp vec3 vWorldPos;
out mediump vec3 vNormal;
out mediump float vLocalY;
out mediump float vTint;
out mediump vec2 vFogData;

${SHARED_GLSL_INST_HASH}

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  highp float uTime = uWorldOriginAndTime.w;
  highp float uFogDensity = uFogColorAndDensity.w;

  highp vec3 instLocal = aInstance.xyz + uChunkLocalOrigin;
  highp vec3 instWorld = instLocal + uWorldOriginAndTime.xyz;
  highp float distToCam = length(instLocal - uCameraPos);

  // 3-ALU unpack from compressed vec4.w
  float rawScale = floor(aInstance.w) * (1.0 / 256.0);
  float rotY = fract(aInstance.w) * 6.2831853;
  highp float h = instHash2(instWorld.xz);
  float phaseSeed = float(h) * 6.2831853;
  float instTint = 0.84 + float(fract(h * 17.31)) * 0.28;

  // Smoothly collapse scale into ground before fog wall (Stage 2 Blueprint §1 & §4)
  float distFade = 1.0 - smoothstep(float(uCullStart), float(uCullEnd), float(distToCam));
  float scale = rawScale * distFade;

  float c = cos(rotY);
  float s = sin(rotY);
  vec3 rotated = vec3(
    aPosition.x * c + aPosition.z * s,
    aPosition.y,
    -aPosition.x * s + aPosition.z * c
  ) * scale;

  vec3 rotNormal = vec3(
    aNormal.x * c + aNormal.z * s,
    aNormal.y,
    -aNormal.x * s + aNormal.z * c
  );

  // Unison organic wind wave offset by per-instance world XZ + deterministic phaseSeed in highp
  highp float wavePhase = uTime * 1.45 + instWorld.x * 0.085 + instWorld.z * 0.062 + phaseSeed;
  highp float gustPhase = uTime * 0.58 + instWorld.x * 0.025 - instWorld.z * 0.031;
  float sway = (sin(float(wavePhase)) * 0.72 + sin(float(gustPhase)) * 0.42) * aLocalY * aLocalY * float(uWindAmp) * distFade;
  rotated.x += sway;
  rotated.z += sway * 0.45;

  highp vec3 finalLocal = instLocal + rotated;
  highp vec3 finalWorld = finalLocal + uWorldOriginAndTime.xyz;
  vLocalPos = finalLocal;
  vWorldPos = finalWorld;
  vNormal = vec3(rotNormal / (length(rotNormal) + 1e-5));
  vLocalY = aLocalY;
  vTint = instTint;

  vec3 rayDir = vec3((finalLocal - uCameraPos) / (length(finalLocal - uCameraPos) + 1e-5));
  float distFog = 1.0 - exp(-pow(max(float(distToCam * uFogDensity), 0.0001), 1.65));
  float heightMist = exp(-max(float(finalWorld.y), 0.0) * 0.18) * (1.0 - exp(-float(distToCam) * 0.006)) * 0.32;
  float fogFactor = clamp(max(distFog, distFog * 0.85 + heightMist), 0.0, 1.0);
  float mieGlow = pow(max(dot(rayDir, normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0))), 0.0001), 6.0);
  vFogData = vec2(fogFactor, mieGlow);

  gl_Position = uViewProj * vec4(finalLocal, 1.0);
}
`;

export const FOLIAGE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in highp vec3 vWorldPos;
in mediump vec3 vNormal;
in mediump float vLocalY;
in mediump float vTint;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump vec3 uSssColor;
uniform mediump vec3 uBaseAlbedo;
uniform mediump float uSssStrength;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  vec3 uSunDir = vec3(uSunDirAndIntensity.xyz);
  float uSunIntensity = float(uSunDirAndIntensity.w);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  float uExposure = float(uCameraPosAndExposure.w);

  // ZERO discard alpha-test — preserves mobile TBDR early-Z rejection!
  vec3 N = vec3(vNormal / (length(vNormal) + 1e-5));
  if (!gl_FrontFacing) {
    N = -N;
  }

  highp vec3 viewVec = uCameraPos - vLocalPos;
  highp float viewDist = length(viewVec);
  vec3 V = vec3(viewVec / (viewDist + 1e-5));
  vec3 L = normalize(uSunDir + vec3(0.0, 1e-5, 0.0));

  // Ground roots cleanly into Mirror Flats reflection (bottom 25% darkened)
  float rootAO = mix(0.32, 1.0, smoothstep(0.0, 0.28, vLocalY));
  vec3 albedo = uBaseAlbedo * vTint * mix(0.78, 1.2, vLocalY);

  // Soft wrap diffuse + sky bounce prevents reed ribbons from clipping to harsh black silhouettes
  float wrap = clamp((dot(N, L) + 0.65) / 1.65, 0.0, 1.0);
  vec3 hemiAmbient = max(uAmbientColor * mix(1.05, 1.95, clamp(vLocalY * 0.65 + 0.35, 0.0, 1.0)), vec3(0.04));
  vec3 skyBounce = uFogColor * 0.24;
  vec3 litColor = albedo * (hemiAmbient + skyBounce + uSunColor * wrap * uSunIntensity * 0.82) * rootAO;

  // Exponential back-lit subsurface scattering glow (#9E9682 warm straw -> amber/rust at dusk)
  vec3 sssVec = normalize(-L + N * 0.28 + vec3(0.0, 1e-5, 0.0));
  float sss = pow(max(dot(V, sssVec), 0.0001), 3.0) * uSssStrength * (0.35 + 0.65 * vLocalY);
  litColor += uSssColor * sss * rootAO;

  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.16);
  vec3 finalLinear = applyUnravelDesat(mix(litColor, horizonGlow, vFogData.x), uUnravelFactor);

  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 6. POST ACES FILMIC TONEMAPPING & SRGB GAMMA PASS (RGBA16F -> screen)
 * ────────────────────────────────────────────────────────────────────────── */
export const POST_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

out highp vec2 vUv;

void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

export const POST_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec2 vUv;

uniform sampler2D uHdrTex;
uniform mediump float uExposure;
uniform mediump float uChalkFade;
uniform mediump float uMonoFlash;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  vec3 hdr = max(texture(uHdrTex, vUv).rgb, vec3(0.0));
  // Subtle cinematic vignette keeping stark focus toward horizon center
  vec2 centered = vUv * 2.0 - 1.0;
  float vig = 1.0 - smoothstep(0.68, 1.55, dot(centered, centered)) * 0.18;
  vec3 mapped = acesFilm(hdr * uExposure * 0.96 * vig);
  // Silent monochrome flash on Aperture SEVER / Fog-Banish onset
  if (uMonoFlash > 0.001) {
    float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    vec3 mono = vec3(smoothstep(0.06, 0.88, luma * 1.18 + 0.12));
    mapped = mix(mapped, mono, clamp(uMonoFlash, 0.0, 1.0));
  }
  // Silent chalk-fog fade (#DFDDD7 linear ~0.73, 0.72, 0.68) for zero-text Fog-Banish recovery
  if (uChalkFade > 0.001) {
    mapped = mix(mapped, vec3(0.73, 0.72, 0.68), clamp(uChalkFade, 0.0, 1.0));
  }
  float dither = (ign(gl_FragCoord.xy) - 0.5) * (3.0 / 255.0);
  vec3 srgb = pow(max(mapped, vec3(0.0001)), vec3(1.0 / 2.2)) + vec3(dither);
  fragColor = vec4(clamp(srgb, 0.0, 1.0), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 7. STAGE 3 BIOME RESOURCE SHADER (glint + subtle emissive pulse, zero discard)
 * ────────────────────────────────────────────────────────────────────────── */
export const RESOURCE_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in float aLocalY;

// Per-instance 16-byte compressed vec4: [localX, localY, localZ, w=0 when harvested]
layout(location = 3) in vec4 aInstance;

${FRAME_GLOBALS_UBO}
uniform highp vec3 uChunkLocalOrigin;

out highp vec3 vLocalPos;
out mediump vec3 vNormal;
out mediump float vLocalY;
out mediump float vTint;
out highp float vPhase;
out mediump vec2 vFogData;

${SHARED_GLSL_INST_HASH}

void main() {
  // Collapse harvested instances immediately (w == 0 via 16B gl.bufferSubData)
  float rawScale = floor(aInstance.w) * (1.0 / 256.0);
  if (rawScale <= 0.001) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vLocalPos = vec3(0.0);
    vNormal = vec3(0.0, 1.0, 0.0);
    vLocalY = 0.0;
    vTint = 0.0;
    vPhase = 0.0;
    vFogData = vec2(0.0);
    return;
  }

  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  highp float uFogDensity = uFogColorAndDensity.w;
  highp vec3 instLocal = aInstance.xyz + uChunkLocalOrigin;
  highp vec3 instWorld = instLocal + uWorldOriginAndTime.xyz;
  highp float distToCam = length(instLocal - uCameraPos);
  float distFade = 1.0 - smoothstep(68.0, 90.0, float(distToCam));
  float scale = rawScale * distFade;

  float rotY = fract(aInstance.w) * 6.2831853;
  highp float h = instHash2(instWorld.xz);
  float c = cos(rotY);
  float s = sin(rotY);
  vec3 rotated = vec3(
    aPosition.x * c + aPosition.z * s,
    aPosition.y,
    -aPosition.x * s + aPosition.z * c
  ) * scale;
  vec3 rotNormal = vec3(
    aNormal.x * c + aNormal.z * s,
    aNormal.y,
    -aNormal.x * s + aNormal.z * c
  );

  highp vec3 finalLocal = instLocal + rotated;
  highp vec3 finalWorld = finalLocal + uWorldOriginAndTime.xyz;
  vLocalPos = finalLocal;
  vNormal = vec3(rotNormal / (length(rotNormal) + 1e-5));
  vLocalY = aLocalY;
  vTint = 0.88 + float(fract(h * 17.31)) * 0.22;
  vPhase = h * 6.2831853;

  highp vec3 camToVert = finalLocal - uCameraPos;
  highp float camDist = length(camToVert);
  vec3 rayDir = vec3(camToVert / (camDist + 1e-5));
  float distFog = 1.0 - exp(-pow(max(float(camDist * uFogDensity), 0.0001), 1.65));
  float heightMist = exp(-max(float(finalWorld.y), 0.0) * 0.18) * (1.0 - exp(-float(camDist) * 0.006)) * 0.30;
  float fogFactor = clamp(max(distFog, distFog * 0.85 + heightMist), 0.0, 1.0);
  float mieGlow = pow(max(dot(rayDir, normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0))), 0.0001), 6.0);
  vFogData = vec2(fogFactor, mieGlow);

  gl_Position = uViewProj * vec4(finalLocal, 1.0);
}
`;

export const RESOURCE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in mediump vec3 vNormal;
in mediump float vLocalY;
in mediump float vTint;
in highp float vPhase;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump vec3 uBaseAlbedo;
uniform mediump vec3 uEmissiveColor;
uniform mediump float uEmissiveStrength;
uniform mediump float uGlintBoost;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  vec3 uSunDir = vec3(uSunDirAndIntensity.xyz);
  float uSunIntensity = float(uSunDirAndIntensity.w);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  highp float uTime = uWorldOriginAndTime.w;
  float uExposure = float(uCameraPosAndExposure.w);

  vec3 N = vec3(vNormal / (length(vNormal) + 1e-5));
  highp vec3 viewVec = uCameraPos - vLocalPos;
  highp float viewDist = length(viewVec);
  vec3 V = vec3(viewVec / (viewDist + 1e-5));
  vec3 L = normalize(uSunDir + vec3(0.0, 1e-5, 0.0));
  vec3 H = normalize(L + V + vec3(0.0, 1e-5, 0.0));

  float NdotL = max(dot(N, L), 0.0);
  float direct = smoothstep(0.0, 0.9, NdotL);
  vec3 hemi = max(uAmbientColor * mix(0.75, 1.45, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)), vec3(0.04));
  vec3 albedo = uBaseAlbedo * vTint * mix(0.72, 1.18, vLocalY);

  // Subtle specular + periodic emissive glint pulse (calm across distances)
  float spec = pow(max(dot(N, H), 0.0001), 40.0) * (0.45 + 0.55 * direct);
  float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.4);
  highp float pulseWave = sin(uTime * 1.85 + vPhase * 2.1);
  float pulse = 0.55 + 0.45 * float(pulseWave);
  float glintFade = 1.0 - smoothstep(60.0, 175.0, float(viewDist));

  vec3 lit = albedo * (hemi + uSunColor * direct * uSunIntensity);
  lit += uSunColor * (spec * (0.55 + uGlintBoost * 0.95) + fresnel * (0.22 + uGlintBoost * 0.55)) * glintFade;
  lit += uEmissiveColor * (uEmissiveStrength + uGlintBoost * 0.55) * pulse * (0.45 + 0.55 * vLocalY);

  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.16);
  vec3 finalLinear = applyUnravelDesat(mix(lit, horizonGlow, vFogData.x), uUnravelFactor);
  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 8. RESOURCE DRIFTING MOTES SHADER (shares resource DYNAMIC_DRAW VBO)
 * ────────────────────────────────────────────────────────────────────────── */
export const MOTE_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 2) in float aMotePhase; // 0.0, 0.5, 1.0

layout(location = 3) in vec4 aInstance;

${FRAME_GLOBALS_UBO}
uniform highp vec3 uChunkLocalOrigin;

out mediump float vAlpha;
out highp float vViewDist;

${SHARED_GLSL_INST_HASH}

void main() {
  float rawScale = floor(aInstance.w) * (1.0 / 256.0);
  if (rawScale <= 0.001) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vAlpha = 0.0;
    vViewDist = 999.0;
    return;
  }

  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  highp float uTime = uWorldOriginAndTime.w;
  highp vec3 instLocal = aInstance.xyz + uChunkLocalOrigin;
  highp vec3 instWorld = instLocal + uWorldOriginAndTime.xyz;
  highp float distToCam = length(instLocal - uCameraPos);
  float distFade = 1.0 - smoothstep(55.0, 90.0, float(distToCam));
  if (distFade <= 0.001) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vAlpha = 0.0;
    vViewDist = float(distToCam);
    return;
  }

  // Deterministic phaseSeed derived from world XZ (phase-locked across origin shifts)
  highp float phaseSeed = instHash2(instWorld.xz) * 6.2831853;
  highp float cycle = fract(uTime * 0.22 + phaseSeed * 0.159 + aMotePhase);
  highp float ang = uTime * 0.85 + phaseSeed + aMotePhase * 6.283185;
  float orbitR = 0.36 + 0.18 * float(cycle);
  float lifeFade = sin(float(cycle) * 3.1415926);

  vec3 offset = vec3(
    cos(float(ang)) * orbitR,
    0.45 + float(cycle) * 2.15,
    sin(float(ang)) * orbitR
  );

  float moteScale = (0.75 + 0.45 * lifeFade) * distFade;
  highp vec3 finalLocal = instLocal + offset + aPosition * moteScale;
  vAlpha = lifeFade * distFade * 0.72;
  vViewDist = float(distToCam);
  gl_Position = uViewProj * vec4(finalLocal, 1.0);
}
`;

export const MOTE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in mediump float vAlpha;
in highp float vViewDist;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uMoteColor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  vec3 outCol = finalizeOutput(uMoteColor, float(uCameraPosAndExposure.w), uOutputLinear, gl_FragCoord.xy);
  fragColor = vec4(outCol, clamp(vAlpha, 0.0, 0.82));
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 9. SOLITARY NPC SHADER (highp uTime cloak drift, silhouette rim)
 * ────────────────────────────────────────────────────────────────────────── */
export const NPC_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in float aSwayWeight;

${FRAME_GLOBALS_UBO}
uniform mat4 uModel;
uniform highp float uSwayAmp;

out highp vec3 vLocalPos;
out highp vec3 vWorldPos;
out mediump vec3 vNormal;
out mediump vec2 vFogData;

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  highp float uTime = uWorldOriginAndTime.w;
  highp float uFogDensity = uFogColorAndDensity.w;
  vec3 pos = aPosition;
  if (uSwayAmp > 0.0001 && aSwayWeight > 0.0001) {
    highp float w = uTime * 1.35 + pos.y * 1.2 + uModel[3].x * 0.13;
    pos.x += sin(float(w)) * aSwayWeight * float(uSwayAmp);
    pos.z += cos(float(w * 0.73)) * aSwayWeight * float(uSwayAmp) * 0.55;
  }

  highp vec4 localPos4 = uModel * vec4(pos, 1.0);
  highp vec3 worldPos = localPos4.xyz + uWorldOriginAndTime.xyz;
  vLocalPos = localPos4.xyz;
  vWorldPos = worldPos;
  highp vec3 rn = mat3(uModel) * aNormal;
  vNormal = vec3(rn / (length(rn) + 1e-5));

  highp vec3 camToVert = localPos4.xyz - uCameraPos;
  highp float distToCam = length(camToVert);
  vec3 rayDir = vec3(camToVert / (distToCam + 1e-5));
  float distFog = 1.0 - exp(-pow(max(float(distToCam * uFogDensity) * 0.72, 0.0001), 1.65));
  float heightMist = exp(-max(float(worldPos.y), 0.0) * 0.18) * (1.0 - exp(-float(distToCam) * 0.006)) * 0.24;
  float fogFactor = clamp(max(distFog, distFog * 0.85 + heightMist), 0.0, 0.92);
  float mieGlow = pow(max(dot(rayDir, normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0))), 0.0001), 6.0);
  vFogData = vec2(fogFactor, mieGlow);

  gl_Position = uViewProj * localPos4;
}
`;

export const NPC_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in highp vec3 vWorldPos;
in mediump vec3 vNormal;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump vec3 uAlbedo;
uniform mediump float uEmissive;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  vec3 uSunDir = vec3(uSunDirAndIntensity.xyz);
  float uSunIntensity = float(uSunDirAndIntensity.w);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  float uExposure = float(uCameraPosAndExposure.w);

  vec3 N = vec3(vNormal / (length(vNormal) + 1e-5));
  highp vec3 viewVec = uCameraPos - vLocalPos;
  highp float viewDist = length(viewVec);
  vec3 V = vec3(viewVec / (viewDist + 1e-5));
  vec3 L = normalize(uSunDir + vec3(0.0, 1e-5, 0.0));

  float NdotL = max(dot(N, L), 0.0);
  float direct = smoothstep(0.0, 0.92, NdotL);
  vec3 hemi = max(uAmbientColor * mix(0.55, 1.35, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)), vec3(0.04));
  float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.6);

  vec3 lit = uAlbedo * (hemi + uSunColor * direct * uSunIntensity);
  lit += uSunColor * fresnel * 0.14;
  lit += uAlbedo * uEmissive;

  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.14);
  vec3 finalLinear = applyUnravelDesat(mix(lit, horizonGlow, vFogData.x), uUnravelFactor);
  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 10. ARTICULATED WANDERER SHADER (12-bone GPU rig, cloth/scarf, Fresnel rim)
 * ────────────────────────────────────────────────────────────────────────── */
export const PLAYER_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aBoneIndex;
layout(location = 4) in float aClothWeight;

${FRAME_GLOBALS_UBO}
uniform mat4 uModel;
uniform mat4 uBones[12];
uniform highp vec3 uPlayerVel; // character-local velocity (x=side, y=up, z=forward speed)
uniform mediump float uWingSpread;
uniform mediump float uFogStrength;
uniform mediump float uGunScale;

out highp vec3 vLocalPos;
out highp vec3 vWorldPos;
out mediump vec3 vNormal;
out mediump vec3 vColor;
out mediump vec2 vFogData;
out mediump vec3 vModelPos;
out mediump float vClothWeight;

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  highp float uTime = uWorldOriginAndTime.w;
  highp float uFogDensity = uFogColorAndDensity.w;
  int boneIdx = clamp(int(aBoneIndex + 0.5), 0, 11);
  vec3 pos = aPosition;
  vec3 nrm = aNormal;

  // Stamped-steel Grease Gun visibility toggle on RightForearm (aClothWeight > 1.5)
  if (aClothWeight > 1.5) {
    pos = mix(vec3(-0.234, 0.84, 0.02), pos, clamp(uGunScale, 0.0, 1.0));
  }

  // Symmetric mantle / delta-wing unfold for split poncho (aClothWeight < 0.0)
  if (aClothWeight < -0.001) {
    float wingSpan = -aClothWeight;
    float sideSign = pos.x >= 0.0 ? 1.0 : -1.0;
    vec3 hinge = vec3(sideSign * 0.06, 1.48, -0.02);
    vec3 rel = pos - hinge;

    // Roll outward horizontally to ~76 deg into wide sweeping delta wings on GLIDE
    // Smooth mask keeps the center-back spine (x = 0) cleanly anchored between both wings
    float sideMask = smoothstep(0.0, 0.08, abs(pos.x));
    float spreadAng = uWingSpread * 1.32 * sideMask;
    float roll = sideSign * spreadAng;
    float cr = cos(roll);
    float sr = sin(roll);
    vec3 rolled = vec3(
      rel.x * cr - rel.y * sr,
      rel.x * sr + rel.y * cr,
      rel.z
    );
    vec3 rolledNrm = vec3(
      nrm.x * cr - nrm.y * sr,
      nrm.x * sr + nrm.y * cr,
      nrm.z
    );

    // Extra aerodynamic sweep back & wingspan stretch during GLIDE
    rolled.x += sideSign * uWingSpread * wingSpan * 0.48 * sideMask;
    rolled.y += uWingSpread * wingSpan * 0.14 * sideMask;
    rolled.z -= uWingSpread * wingSpan * 0.34;

    // Subtle wind flutter along outer trailing hem (reacts to speed)
    float speedMag = length(uPlayerVel);
    float windAmp = (0.012 + clamp(speedMag * 0.0045, 0.0, 0.065)) * wingSpan;
    highp float wave = uTime * (2.6 + clamp(speedMag * 0.35, 0.0, 6.0)) + pos.x * 5.2 + pos.y * 2.4;
    rolled.y += sin(float(wave)) * windAmp;
    rolled.z -= (sin(float(wave * 0.8 + 1.1)) * 0.5 + 0.5) * windAmp * 1.1;

    pos = hinge + rolled;
    nrm = rolledNrm;
  }

  // Apply hierarchical GPU bone transform
  mat4 boneMat = uBones[boneIdx];
  vec3 skinnedPos = (boneMat * vec4(pos, 1.0)).xyz;
  vec3 skinnedNrm = mat3(boneMat) * nrm;

  // Flowing 14-quad trailing scarf displacement (0.0 < aClothWeight < 1.25)
  if (aClothWeight > 0.001 && aClothWeight < 1.25) {
    float w = aClothWeight;
    float wPow = w * w;
    float speedMag = length(uPlayerVel);
    float speedNorm = clamp(speedMag / 13.0, 0.0, 1.35);
    float windBlend = smoothstep(0.02, 0.85, speedNorm);

    // Anchor wind trail cleanly to the skinned collar back point (bone 1 = Torso)
    // so torso lean/pitch never levers the scarf awkwardly above the hood
    vec3 collarAnchor = (uBones[1] * vec4(0.0, 1.485, -0.185, 1.0)).xyz;
    float halfWidth = pos.x; // preserve left/right ribbon width & front/back thickness
    float trailLen = 0.92 + speedNorm * 0.42;
    // Preserve double-sided thickness when lifted horizontally (prevents coplanar z-fighting)
    float thicknessOff = aNormal.z >= 0.0 ? 0.0045 : -0.0045;
    vec3 streamPos = vec3(
      collarAnchor.x + halfWidth,
      collarAnchor.y - w * 0.14 - wPow * 0.04 + thicknessOff,
      collarAnchor.z - w * trailLen
    );

    // Smoothly lift downward-draped idle scarf into horizontal flowing ribbon as speed rises
    skinnedPos = mix(skinnedPos, streamPos, windBlend);

    // Gentle outward breeze lift so idle tip hovers softly clear of legs
    skinnedPos.z -= (1.0 - windBlend) * 0.08 * wPow;

    // Lateral velocity inertia whip
    skinnedPos.x -= clamp(uPlayerVel.x * 0.032, -0.35, 0.35) * wPow;

    // Travelling multi-harmonic wind waves reacting strongly to speed
    highp float freq = 2.4 + speedNorm * 7.8;
    highp float ph1 = uTime * freq - w * 6.8;
    highp float ph2 = uTime * (freq * 1.47) - w * 11.2 + 1.3;
    float latAmp = (0.032 + speedNorm * 0.18) * wPow;
    float vertAmp = (0.014 + speedNorm * 0.11) * wPow;
    skinnedPos.x += (sin(float(ph1)) * 0.72 + sin(float(ph2)) * 0.28) * latAmp;
    skinnedPos.y += (cos(float(ph1 * 0.92)) * 0.65 + sin(float(ph2)) * 0.35) * vertAmp;
    // Slight vertical pull reaction when jumping / falling (clamped clear of ground & hood)
    skinnedPos.y += clamp(-uPlayerVel.y * 0.025, -0.22, 0.28) * wPow;
  }

  highp vec4 localPos4 = uModel * vec4(skinnedPos, 1.0);
  highp vec3 worldPos = localPos4.xyz + uWorldOriginAndTime.xyz;
  vLocalPos = localPos4.xyz;
  vWorldPos = worldPos;
  highp vec3 worldNrm = mat3(uModel) * skinnedNrm;
  vNormal = vec3(worldNrm / (length(worldNrm) + 1e-5));
  vColor = aColor;
  vModelPos = aPosition;
  vClothWeight = aClothWeight;

  highp vec3 camToVert = localPos4.xyz - uCameraPos;
  highp float distToCam = length(camToVert);
  vec3 rayDir = vec3(camToVert / (distToCam + 1e-5));
  float distFog = 1.0 - exp(-pow(max(float(distToCam * uFogDensity) * uFogStrength, 0.0001), 1.65));
  float heightMist = exp(-max(float(worldPos.y), 0.0) * 0.18) * (1.0 - exp(-float(distToCam) * 0.006)) * 0.28 * uFogStrength;
  float fogFactor = clamp(max(distFog, distFog * 0.85 + heightMist), 0.0, 0.92);
  float mieGlow = pow(max(dot(rayDir, normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0))), 0.0001), 6.0);
  vFogData = vec2(fogFactor, mieGlow);

  gl_Position = uViewProj * localPos4;
}
`;

export const PLAYER_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in highp vec3 vWorldPos;
in mediump vec3 vNormal;
in mediump vec3 vColor;
in mediump vec2 vFogData;
in mediump vec3 vModelPos;
in mediump float vClothWeight;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform highp float uClipY;
uniform mediump float uGhostMix;
uniform mediump float uGhostAlpha;
uniform mediump float uPlayerFracture;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  vec3 uSunDir = vec3(uSunDirAndIntensity.xyz);
  float uSunIntensity = float(uSunDirAndIntensity.w);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  float uExposure = float(uCameraPosAndExposure.w);

  // Mirror Flats planar reflection height clip
  if (vWorldPos.y < uClipY) {
    discard;
  }

  vec3 N = vec3(vNormal / (length(vNormal) + 1e-5));
  highp vec3 viewVec = uCameraPos - vLocalPos;
  highp float viewDist = length(viewVec);
  vec3 V = vec3(viewVec / (viewDist + 1e-5));
  vec3 L = normalize(uSunDir + vec3(0.0, 1e-5, 0.0));

  // Wet-hem darkening below world y = 0.35m (Mirror Flats shoreline grounding)
  float hWorld = float(vWorldPos.y);
  float wetHem = 1.0 - smoothstep(0.02, 0.35, hWorld);
  vec3 baseAlbedo = vColor * mix(1.0, 0.42, wetHem * 0.85);

  float NdotL = max(dot(N, L), 0.0);
  float directLight = smoothstep(0.0, 0.92, NdotL);
  vec3 hemiAmbient = max(uAmbientColor * mix(0.55, 1.38, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)), vec3(0.04));
  vec3 litColor = baseAlbedo * (hemiAmbient + uSunColor * directLight * uSunIntensity);

  // Subtle wet sheen near shoreline boots/hem
  vec3 H = normalize(L + V + vec3(0.0, 1e-5, 0.0));
  float wetSpec = pow(max(dot(N, H), 0.0001), 48.0) * wetHem * 0.28;
  litColor += uSunColor * wetSpec;

  // Grazing Fresnel rim light (#DCD8D0 linear ~0.71,0.68,0.62 at 0.28 strength)
  float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.0);
  vec3 rimColor = vec3(0.715, 0.684, 0.627);
  litColor += rimColor * fresnel * 0.28;

  // Porcelain Fracture cracks carved onto pale face mask & gun collar (uPlayerFracture 1 | 2)
  float rustCrackGlow = 0.0;
  if (uPlayerFracture > 0.5 && vClothWeight < 1.5 && vColor.r > 0.52 && vColor.b > 0.42 && vModelPos.y > 1.44) {
    float waveA = abs(sin((vModelPos.y - 1.62) * 34.0 + sin(vModelPos.x * 52.0) * 1.45));
    float seamA = 1.0 - smoothstep(0.02, uPlayerFracture > 1.5 ? 0.14 : 0.075, waveA);
    float waveB = abs((vModelPos.x * 1.8 + (vModelPos.y - 1.66) * 0.9) + sin(vModelPos.y * 42.0) * 0.03);
    float seamB = uPlayerFracture > 1.5 ? (1.0 - smoothstep(0.008, 0.045, waveB)) : 0.0;
    float crackMask = clamp(max(seamA, seamB), 0.0, 1.0);
    vec3 rustLinear = vec3(0.32, 0.055, 0.024);
    litColor = mix(litColor, rustLinear * (1.1 + uPlayerFracture * 0.45), crackMask * 0.92);
    rustCrackGlow = crackMask;
  }

  // Matching two-layer height fog + directional sun Mie glow
  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.14);
  vec3 finalLinear = mix(litColor, horizonGlow, vFogData.x);
  finalLinear = applyUnravelDesat(finalLinear, uUnravelFactor * (1.0 - rustCrackGlow * 0.85));

  // Phase 4 Resonance Echo Mirage reuse: translucent chalk silhouette
  if (uGhostMix > 0.001) {
    vec3 ghostRim = vec3(0.90, 0.89, 0.86) * (0.62 + 0.92 * fresnel);
    finalLinear = mix(finalLinear, mix(ghostRim, horizonGlow, vFogData.x * 0.45), clamp(uGhostMix, 0.0, 1.0));
  }

  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), clamp(uGhostAlpha, 0.0, 1.0));
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 11. MESO-SCALE BRUTALIST STRUCTURE SHADER (Phase 2, 16B vec4 instanced)
 * ────────────────────────────────────────────────────────────────────────── */
export const STRUCTURE_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aEdgeFlag;
layout(location = 4) in vec4 aInstance; // (localX, localY, localZ, packedScaleYaw)

${FRAME_GLOBALS_UBO}
uniform mediump float uFogStrength;

out highp vec3 vWorldPos;
out mediump vec3 vNormal;
out mediump vec3 vColor;
out mediump float vEdgeFlag;
out mediump vec2 vFogData;

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  highp float uFogDensity = uFogColorAndDensity.w;

  float scale = floor(aInstance.w) * (1.0 / 256.0);
  float rotY = fract(aInstance.w) * 6.2831853;
  float cy = cos(rotY);
  float sy = sin(rotY);

  vec3 scaled = aPosition * scale;
  vec3 rotated = vec3(
    scaled.x * cy + scaled.z * sy,
    scaled.y,
    -scaled.x * sy + scaled.z * cy
  );
  vec3 rotNrm = vec3(
    aNormal.x * cy + aNormal.z * sy,
    aNormal.y,
    -aNormal.x * sy + aNormal.z * cy
  );

  highp vec3 localPos = rotated + aInstance.xyz;
  highp vec3 worldPos = localPos + uWorldOriginAndTime.xyz;
  vWorldPos = worldPos;
  vNormal = normalize(rotNrm + vec3(0.0, 1e-5, 0.0));
  vColor = aColor;
  vEdgeFlag = aEdgeFlag;

  highp vec3 camToVert = localPos - uCameraPos;
  highp float distToCam = length(camToVert);
  vec3 rayDir = vec3(camToVert / (distToCam + 1e-5));
  float distFog = 1.0 - exp(-pow(max(float(distToCam * uFogDensity) * uFogStrength, 0.0001), 1.65));
  float heightMist = exp(-max(float(worldPos.y), 0.0) * 0.18) * (1.0 - exp(-float(distToCam) * 0.006)) * 0.28 * uFogStrength;
  float fogFactor = clamp(max(distFog, distFog * 0.85 + heightMist), 0.0, 0.94);
  float mieGlow = pow(max(dot(rayDir, normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0))), 0.0001), 6.0);
  vFogData = vec2(fogFactor, mieGlow);

  gl_Position = uViewProj * vec4(localPos, 1.0);
}
`;

export const STRUCTURE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vWorldPos;
in mediump vec3 vNormal;
in mediump vec3 vColor;
in mediump float vEdgeFlag;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform highp float uClipY;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  if (vWorldPos.y < uClipY) {
    discard;
  }

  vec3 uSunDir = normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0));
  float uSunIntensity = float(uSunDirAndIntensity.w);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  float uExposure = float(uCameraPosAndExposure.w);

  vec3 N = normalize(vNormal + vec3(0.0, 1e-5, 0.0));
  float NdotL = max(dot(N, uSunDir), 0.0);
  float directLight = smoothstep(0.0, 0.92, NdotL);
  vec3 hemiAmbient = max(uAmbientColor * mix(0.55, 1.35, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)), vec3(0.04));

  // Wet-base darkening below world y = 0.35m for grounded shoreline ruins
  float wetMask = 1.0 - smoothstep(0.02, 0.35, float(vWorldPos.y));
  vec3 baseAlbedo = vColor * mix(1.0, 0.48, wetMask * 0.85);

  // Subtle fwidth() architectural edge wear on crisp brutalist facets
  vec3 nGrad = fwidth(N);
  float edgeWear = smoothstep(0.18, 0.55, length(nGrad)) * vEdgeFlag * 0.09;
  baseAlbedo += vec3(edgeWear);

  vec3 litColor = baseAlbedo * (hemiAmbient + uSunColor * directLight * uSunIntensity);
  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.14);
  vec3 finalLinear = applyUnravelDesat(mix(litColor, horizonGlow, vFogData.x), uUnravelFactor);

  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 12. SPARSE ENVIRONMENTAL PROP SHADER (Phase 3, 16B vec4, ZERO discard)
 * ────────────────────────────────────────────────────────────────────────── */
export const PROP_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aSwayWeight;
layout(location = 4) in vec4 aInstance; // (localX, localY, localZ, packedScaleYaw)

${FRAME_GLOBALS_UBO}
uniform highp vec3 uChunkLocalOrigin;
uniform highp float uWindScale;

out highp vec3 vWorldPos;
out mediump vec3 vNormal;
out mediump vec3 vColor;
out mediump vec2 vFogData;

${SHARED_GLSL_INST_HASH}

void main() {
  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  highp float uTime = uWorldOriginAndTime.w;
  highp float uFogDensity = uFogColorAndDensity.w;

  highp vec3 instLocal = uChunkLocalOrigin + aInstance.xyz;
  highp vec2 instWorldXZ = instLocal.xz + uWorldOriginAndTime.xz;
  highp float distToCam = length(instLocal - uCameraPos);

  // Smooth distance scale-cull (zero pop-in, strictly opaque)
  float fade = 1.0 - smoothstep(55.0, 75.0, float(distToCam));
  float scale = floor(aInstance.w) * (1.0 / 256.0) * fade;
  float rotY = fract(aInstance.w) * 6.2831853;
  float phaseSeed = float(instHash2(instWorldXZ * 0.37)) * 6.2831853;
  float tint = 0.88 + float(instHash2(instWorldXZ * 0.19 + vec2(4.1, 7.3))) * 0.24;

  // Gentle hanging plumb-weight sway driven by highp uTime (boosted by Ash-Wind Squall)
  vec3 pos = aPosition;
  float wScale = max(1.0, float(uWindScale));
  pos.x += sin(float(uTime) * 1.45 + phaseSeed) * 0.06 * aSwayWeight * wScale;
  pos.z += cos(float(uTime) * 1.18 + phaseSeed * 0.7) * 0.04 * aSwayWeight * wScale;

  float cy = cos(rotY);
  float sy = sin(rotY);
  vec3 scaled = pos * scale;
  vec3 rotated = vec3(
    scaled.x * cy + scaled.z * sy,
    scaled.y,
    -scaled.x * sy + scaled.z * cy
  );
  vec3 rotNrm = vec3(
    aNormal.x * cy + aNormal.z * sy,
    aNormal.y,
    -aNormal.x * sy + aNormal.z * cy
  );

  highp vec3 localPos = instLocal + rotated;
  highp vec3 worldPos = localPos + uWorldOriginAndTime.xyz;
  vWorldPos = worldPos;
  vNormal = normalize(rotNrm + vec3(0.0, 1e-5, 0.0));
  vColor = aColor * tint;

  highp vec3 camToVert = localPos - uCameraPos;
  vec3 rayDir = vec3(camToVert / (length(camToVert) + 1e-5));
  float distFog = 1.0 - exp(-pow(max(float(distToCam * uFogDensity) * 0.72, 0.0001), 1.65));
  float heightMist = exp(-max(float(worldPos.y), 0.0) * 0.18) * (1.0 - exp(-float(distToCam) * 0.006)) * 0.28;
  float fogFactor = clamp(max(distFog, distFog * 0.85 + heightMist), 0.0, 0.94);
  float mieGlow = pow(max(dot(rayDir, normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0))), 0.0001), 6.0);
  vFogData = vec2(fogFactor, mieGlow);

  gl_Position = uViewProj * vec4(localPos, 1.0);
}
`;

export const PROP_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vWorldPos;
in mediump vec3 vNormal;
in mediump vec3 vColor;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  // Strictly ZERO discard for full mobile TBDR Early-Z efficiency
  vec3 uSunDir = normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0));
  float uSunIntensity = float(uSunDirAndIntensity.w);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  float uExposure = float(uCameraPosAndExposure.w);

  vec3 N = normalize(vNormal + vec3(0.0, 1e-5, 0.0));
  float NdotL = max(dot(N, uSunDir), 0.0);
  float directLight = smoothstep(0.0, 0.92, NdotL);
  vec3 hemiAmbient = max(uAmbientColor * mix(0.55, 1.35, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)), vec3(0.04));

  float wetMask = 1.0 - smoothstep(0.02, 0.35, float(vWorldPos.y));
  vec3 baseAlbedo = vColor * mix(1.0, 0.50, wetMask * 0.8);

  vec3 litColor = baseAlbedo * (hemiAmbient + uSunColor * directLight * uSunIntensity);
  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.14);
  vec3 finalLinear = applyUnravelDesat(mix(litColor, horizonGlow, vFogData.x), uUnravelFactor);

  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 13. PHASE 4 SKYWARD MONOLITH DRIFT SHADER (1 instanced draw, 3-5 slabs)
 * ────────────────────────────────────────────────────────────────────────── */
export const SKY_SLAB_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
// per-instance: xyz = base offset relative to camera, w = yaw radians
layout(location = 2) in vec4 aSlabOffsetYaw;
// per-instance: xyz = scale (width, height, depth), w = drift speed multiplier
layout(location = 3) in vec4 aSlabScaleSpeed;

${FRAME_GLOBALS_UBO}
uniform highp float uDriftProgress;

out mediump vec3 vNormal;
out mediump float vHeightFade;

void main() {
  highp vec3 uCamPos = uCameraPosAndExposure.xyz;
  float yaw = aSlabOffsetYaw.w + float(uDriftProgress) * 0.12 * aSlabScaleSpeed.w;
  float cy = cos(yaw);
  float sy = sin(yaw);

  vec3 scaled = aPosition * aSlabScaleSpeed.xyz;
  vec3 rotated = vec3(
    scaled.x * cy + scaled.z * sy,
    scaled.y,
    -scaled.x * sy + scaled.z * cy
  );
  vec3 rotNrm = vec3(
    aNormal.x * cy + aNormal.z * sy,
    aNormal.y,
    -aNormal.x * sy + aNormal.z * cy
  );

  // Silent slow horizontal glide across upper sky dome
  highp float driftX = (uDriftProgress - 0.5) * 260.0 * aSlabScaleSpeed.w;
  highp vec3 localPos = vec3(
    uCamPos.x + aSlabOffsetYaw.x + driftX,
    aSlabOffsetYaw.y,
    uCamPos.z + aSlabOffsetYaw.z
  ) + rotated;

  vNormal = normalize(rotNrm + vec3(0.0, 1e-5, 0.0));
  vHeightFade = smoothstep(-0.5, 0.5, aPosition.y);
  gl_Position = uViewProj * vec4(localPos, 1.0);
}
`;

export const SKY_SLAB_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in mediump vec3 vNormal;
in mediump float vHeightFade;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump float uEnvelope;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  vec3 uSunDir = normalize(vec3(uSunDirAndIntensity.xyz) + vec3(0.0, 1e-5, 0.0));
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  float uExposure = float(uCameraPosAndExposure.w);

  vec3 N = normalize(vNormal + vec3(0.0, 1e-5, 0.0));
  float NdotL = max(dot(N, uSunDir), 0.0);
  // Dark megalophobic slate #252930 in linear (~0.019, 0.022, 0.029) softened heavily by upper haze
  vec3 slabBase = vec3(0.019, 0.022, 0.029);
  vec3 lit = slabBase * (0.65 + 0.85 * NdotL) + uSunColor * (pow(max(NdotL, 0.0001), 6.0) * 0.08);
  vec3 hazy = mix(uFogColor * 0.72, lit, 0.52 + 0.25 * vHeightFade);
  float alpha = clamp(uEnvelope * (0.58 + 0.22 * vHeightFade), 0.0, 0.85);
  fragColor = vec4(finalizeOutput(hazy, uExposure, uOutputLinear, gl_FragCoord.xy), alpha);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 14. PHASE 4 ASH-WIND SQUALL FLECKS (64 opaque GPU-wrapped shards, 0 discard)
 * ────────────────────────────────────────────────────────────────────────── */
export const ASH_FLECK_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
// per-instance static seed: xyz in [0..1), w = size/speed factor
layout(location = 1) in vec4 aSeed;

${FRAME_GLOBALS_UBO}
uniform highp vec2 uWindDirXZ;
uniform mediump float uEnvelope;

out mediump float vShade;

void main() {
  highp float uTime = uWorldOriginAndTime.w;
  highp vec3 uCamPos = uCameraPosAndExposure.xyz;
  float boxSize = 28.0;
  float halfBox = 14.0;
  float speed = 9.5 + aSeed.w * 7.5;

  // Pure GPU-wrapped advection inside 28m cube centered on camera (zero CPU loops)
  highp vec3 travel = vec3(
    uWindDirXZ.x * uTime * speed,
    -uTime * (0.85 + aSeed.w * 0.75) + sin(uTime * 1.9 + aSeed.z * 12.0) * 0.45,
    uWindDirXZ.y * uTime * speed
  );
  highp vec3 wrapped = mod(aSeed.xyz * boxSize + travel - uCamPos + vec3(halfBox), boxSize) - vec3(halfBox);
  highp vec3 centerLocal = uCamPos + wrapped;

  // Subtle tumbling spin along wind vector
  float ang = float(uTime) * (2.5 + aSeed.w * 3.0) + aSeed.x * 6.2831853;
  float ca = cos(ang);
  float sa = sin(ang);
  float scale = (0.045 + aSeed.w * 0.055) * clamp(uEnvelope, 0.0, 1.0);
  vec3 p = vec3(
    aPosition.x * ca - aPosition.y * sa,
    aPosition.x * sa + aPosition.y * ca,
    aPosition.z
  ) * scale;
  // Elongate subtly along wind axis for drifting ash streak silhouette
  p.xz += vec2(uWindDirXZ) * aPosition.x * scale * 2.2;

  vShade = 0.65 + 0.35 * aSeed.y;
  gl_Position = uViewProj * vec4(centerLocal + p, 1.0);
}
`;

export const ASH_FLECK_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in mediump float vShade;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uFogColor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  // Strictly opaque, ZERO discard for full mobile Early-Z speed
  vec3 ashCol = mix(vec3(0.18, 0.17, 0.16), uFogColor * 0.85 + vec3(0.14), vShade);
  fragColor = vec4(finalizeOutput(ashCol, float(uCameraPosAndExposure.w), uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 15. PHASE 4 MIRAGE DISSOLVE SALT BURST (24 rising motes, 1 instanced draw)
 * ────────────────────────────────────────────────────────────────────────── */
export const MIRAGE_BURST_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
// per-instance: xyz = unit burst direction, w = phase jitter [0..1)
layout(location = 1) in vec4 aBurstSeed;

${FRAME_GLOBALS_UBO}
uniform highp vec3 uBurstLocalOrigin;
uniform highp float uBurstAge; // 0..2.4s

out mediump float vAlpha;

void main() {
  float normAge = clamp(float(uBurstAge) / 2.4, 0.0, 1.0);
  float spread = (0.35 + aBurstSeed.w * 0.85) * normAge * 4.8;
  float lift = (1.1 + aBurstSeed.w * 2.4) * normAge;
  vec3 offset = vec3(
    aBurstSeed.x * spread,
    0.6 + lift + aBurstSeed.y * 1.1,
    aBurstSeed.z * spread
  );
  float scale = (0.12 + aBurstSeed.w * 0.10) * (1.0 - normAge * 0.65);
  highp vec3 localPos = uBurstLocalOrigin + offset + aPosition * scale;
  vAlpha = (1.0 - normAge) * (1.0 - normAge) * 0.92;
  gl_Position = uViewProj * vec4(localPos, 1.0);
}
`;

export const MIRAGE_BURST_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in mediump float vAlpha;

${FRAME_GLOBALS_UBO}
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  vec3 saltCol = finalizeOutput(vec3(0.92, 0.91, 0.88), float(uCameraPosAndExposure.w), uOutputLinear, gl_FragCoord.xy);
  fragColor = vec4(saltCol, clamp(vAlpha, 0.0, 0.92));
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 13. SURREALIST FAUNA SHADERS (Salt-Skitter 6 Hz & Folded Drifter 5 Hz)
 *     Strictly zero discard, compact 32-byte instanced attributes, frozen UBO
 * ────────────────────────────────────────────────────────────────────────── */
export const SKITTER_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aPartId;

// Per-instance 32-byte stride (two vec4 streams)
layout(location = 4) in vec4 aInstPosYaw;    // .xyz = local pos, .w = yaw
layout(location = 5) in vec4 aInstAnimSalt;  // .x = scale, .y = isScuttle, .z = stopMotionFrame, .w = saltCarried

${FRAME_GLOBALS_UBO}

out vec3 vLocalPos;
out vec3 vNormal;
out vec3 vColor;
out float vPartId;

void main() {
  vec3 pos = aPosition;
  vec3 norm = aNormal;
  float isScuttle = aInstAnimSalt.y;
  float frame = aInstAnimSalt.z;
  float saltCarried = aInstAnimSalt.w;

  // Hide carried Mirror Salt chunk cleanly when already shed
  if (aPartId > 3.5 && saltCarried < 0.5) {
    pos = vec3(0.0);
  }

  // Curled tripod tucks legs tight like a Fractured Polyhedron; scuttling snaps in 6 Hz stop-motion
  if (aPartId > 0.5 && aPartId < 3.5) {
    if (isScuttle < 0.5) {
      pos.xz *= 0.62;
      pos.y = pos.y * 0.72 + 0.04;
    } else {
      float legPhase = frame * 1.9 + aPartId * 2.0944;
      float lift = max(0.0, sin(legPhase)) * 0.14;
      float swing = cos(legPhase) * 0.14;
      pos.y += lift * (1.0 - clamp(pos.y * 2.4, 0.0, 1.0));
      pos.z += swing * (1.0 - clamp(pos.y * 2.4, 0.0, 1.0));
    }
  } else if (isScuttle > 0.5) {
    pos.y += abs(sin(frame * 1.5)) * 0.045;
  }

  pos *= aInstAnimSalt.x;

  float yaw = aInstPosYaw.w;
  float sy = sin(yaw);
  float cy = cos(yaw);
  vec3 rotPos = vec3(pos.x * cy + pos.z * sy, pos.y, -pos.x * sy + pos.z * cy);
  vec3 rotNorm = vec3(norm.x * cy + norm.z * sy, norm.y, -norm.x * sy + norm.z * cy);

  vec3 localWorld = aInstPosYaw.xyz + rotPos;
  vLocalPos = localWorld;
  vNormal = normalize(rotNorm + vec3(0.0, 0.00001, 0.0));
  vColor = aColor;
  vPartId = aPartId;
  gl_Position = uViewProj * vec4(localWorld, 1.0);
}
`;

export const SKITTER_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in vec3 vNormal;
in vec3 vColor;
in float vPartId;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  vec3 N = normalize(vNormal + vec3(0.0, 0.00001, 0.0));
  vec3 L = normalize(uSunDirAndIntensity.xyz + vec3(0.0, 0.00001, 0.0));
  vec3 V = normalize(uCameraPosAndExposure.xyz - vLocalPos + vec3(0.0, 0.0, 0.00001));

  float ndl = max(dot(N, L), 0.0);
  float rim = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.0);
  float isSalt = step(3.5, vPartId);

  vec3 lit = vColor * (uAmbientColor * 0.92 + uSunColor * uSunDirAndIntensity.w * ndl * (0.85 + 0.35 * isSalt));
  lit += vec3(0.86, 0.84, 0.80) * rim * (0.14 + 0.28 * isSalt);

  highp float dist = length(vLocalPos - uCameraPosAndExposure.xyz);
  float fogAmt = 1.0 - exp(-pow(max(dist * uFogColorAndDensity.w, 0.0001), 1.45));
  vec3 finalCol = applyUnravelDesat(mix(lit, uFogColorAndDensity.xyz, clamp(fogAmt, 0.0, 1.0)), uUnravelFactor);

  fragColor = vec4(finalizeOutput(finalCol, uCameraPosAndExposure.w, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

export const DRIFTER_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aPartId;

layout(location = 4) in vec4 aInstPosYaw;     // .xyz = local pos, .w = yaw
layout(location = 5) in vec4 aInstScaleState; // .x = scale, .y = isScatter, .z = stopMotionFrame, .w = flapLock

${FRAME_GLOBALS_UBO}

out vec3 vLocalPos;
out vec3 vNormal;
out vec3 vColor;

void main() {
  vec3 pos = aPosition;
  vec3 norm = aNormal;
  float frame = aInstScaleState.z;
  float flapLock = aInstScaleState.w;

  // 5 Hz quantized stop-motion wing hinge; snaps completely flat when alerted (flapLock > 0.5)
  float side = aPartId < 0.5 ? 1.0 : -1.0;
  float flapAngle = flapLock > 0.5 ? 0.0 : sin(frame * 1.15) * 0.42;
  float cf = cos(flapAngle * side);
  float sf = sin(flapAngle * side);
  vec2 pxy = vec2(pos.x * cf - pos.y * sf, pos.x * sf + pos.y * cf);
  vec2 nxy = vec2(norm.x * cf - norm.y * sf, norm.x * sf + norm.y * cf);
  pos.x = pxy.x;
  pos.y = pxy.y;
  norm.x = nxy.x;
  norm.y = nxy.y;

  pos *= aInstScaleState.x;

  float yaw = aInstPosYaw.w;
  float sy = sin(yaw);
  float cy = cos(yaw);
  vec3 rotPos = vec3(pos.x * cy + pos.z * sy, pos.y, -pos.x * sy + pos.z * cy);
  vec3 rotNorm = vec3(norm.x * cy + norm.z * sy, norm.y, -norm.x * sy + norm.z * cy);

  vec3 localWorld = aInstPosYaw.xyz + rotPos;
  vLocalPos = localWorld;
  vNormal = normalize(rotNorm + vec3(0.0, 0.00001, 0.0));
  vColor = aColor;
  gl_Position = uViewProj * vec4(localWorld, 1.0);
}
`;

export const DRIFTER_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in vec3 vNormal;
in vec3 vColor;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  vec3 N = normalize(vNormal + vec3(0.0, 0.00001, 0.0));
  if (!gl_FrontFacing) N = -N;
  vec3 L = normalize(uSunDirAndIntensity.xyz + vec3(0.0, 0.00001, 0.0));

  float ndl = max(dot(N, L), 0.0);
  float backLight = max(dot(-N, L), 0.0) * 0.45; // bleached-paper backlight translucency
  vec3 lit = vColor * (uAmbientColor * 1.05 + uSunColor * uSunDirAndIntensity.w * (ndl * 0.85 + backLight));

  highp float dist = length(vLocalPos - uCameraPosAndExposure.xyz);
  float fogAmt = 1.0 - exp(-pow(max(dist * uFogColorAndDensity.w, 0.0001), 1.38));
  vec3 finalCol = applyUnravelDesat(mix(lit, uFogColorAndDensity.xyz, clamp(fogAmt * 0.88, 0.0, 1.0)), uUnravelFactor);

  fragColor = vec4(finalizeOutput(finalCol, uCameraPosAndExposure.w, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 16. WIRE-HOUND INSTANCED SHADER (Milestone 3, 32B stride, zero discard)
 * ────────────────────────────────────────────────────────────────────────── */
export const HOUND_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aPartId;

layout(location = 4) in vec4 aInstPosYaw; // .xyz = local pos, .w = yaw
layout(location = 5) in vec4 aInstState;  // .x = scale, .y = commitGlint, .z = legPhase, .w = poseMode (0=crouch, 1=stalk, 2=lunge)

${FRAME_GLOBALS_UBO}

out highp vec3 vLocalPos;
out vec3 vNormal;
out vec3 vColor;
out float vFaceGlint;
out float vPartId;

void main() {
  vec3 pos = aPosition;
  vec3 norm = aNormal;
  float commitGlint = aInstState.y;
  float legPhase = aInstState.z;
  float poseMode = aInstState.w;

  // Motionless dormant crouch pulls torso closer to ground
  if (poseMode < 0.5) {
    pos.y *= 0.72;
  } else if (poseMode > 1.5) {
    // Straight-line lunge stretches body forward along +Z
    pos.z += 0.24 * clamp(pos.y, 0.0, 1.0);
    pos.y *= 0.88;
  }

  // Articulated 3-leg stop-start stride (partIds 1..3)
  if (aPartId > 0.5 && aPartId < 3.5) {
    float footMask = clamp((0.84 - pos.y) / 0.84, 0.0, 1.0);
    float legOff = aPartId * 2.0943951;
    float stride = poseMode < 0.5 ? 0.0 : sin(legPhase + legOff) * footMask;
    pos.z += stride * 0.22;
    pos.y += max(0.0, stride) * 0.14;
  }

  // Oxidized-rust wire tail twitch (partId == 5)
  if (aPartId > 4.5) {
    float whip = sin(uWorldOriginAndTime.w * (poseMode > 0.5 ? 6.8 : 1.2)) * 0.06;
    pos.x += whip * clamp((pos.y - 0.8) * 2.2, 0.0, 1.0);
  }

  pos *= aInstState.x;

  float yaw = aInstPosYaw.w;
  float sy = sin(yaw);
  float cy = cos(yaw);
  vec3 rotPos = vec3(pos.x * cy + pos.z * sy, pos.y, -pos.x * sy + pos.z * cy);
  vec3 rotNorm = vec3(norm.x * cy + norm.z * sy, norm.y, -norm.x * sy + norm.z * cy);

  vec3 localWorld = aInstPosYaw.xyz + rotPos;
  vLocalPos = localWorld;
  vNormal = normalize(rotNorm + vec3(0.0, 0.00001, 0.0));
  vColor = aColor;
  vFaceGlint = (aPartId > 3.5 && aPartId < 4.5) ? commitGlint : 0.0;
  vPartId = aPartId;

  gl_Position = uViewProj * vec4(localWorld, 1.0);
}
`;

export const HOUND_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in vec3 vNormal;
in vec3 vColor;
in float vFaceGlint;
in float vPartId;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  vec3 N = normalize(vNormal + vec3(0.0, 0.00001, 0.0));
  vec3 L = normalize(uSunDirAndIntensity.xyz + vec3(0.0, 0.00001, 0.0));
  vec3 V = normalize(uCameraPosAndExposure.xyz - vLocalPos + vec3(0.0, 0.00001, 0.0));

  float ndl = max(dot(N, L), 0.0);
  float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.0);
  vec3 lit = vColor * (uAmbientColor * 0.92 + uSunColor * uSunDirAndIntensity.w * (ndl * 0.9 + 0.08));
  lit += vec3(0.68, 0.65, 0.60) * fresnel * 0.22;

  // Sodium-orange #D96B27 face-plate glint on 0.65s COMMIT telegraph
  if (vFaceGlint > 0.01) {
    vec3 glintCol = vec3(0.70, 0.145, 0.020) * (1.8 + 1.4 * vFaceGlint);
    lit = mix(lit, glintCol, clamp(vFaceGlint * 0.92, 0.0, 1.0));
  }

  highp float dist = length(vLocalPos - uCameraPosAndExposure.xyz);
  float fogAmt = 1.0 - exp(-pow(max(dist * uFogColorAndDensity.w, 0.0001), 1.55));
  vec3 finalCol = mix(lit, uFogColorAndDensity.xyz, clamp(fogAmt * 0.92, 0.0, 1.0));
  // Exempt porcelain weak-point mask & oxidized rust tail from Unraveling monochrome drain
  if (vPartId < 3.5) {
    finalCol = applyUnravelDesat(finalCol, uUnravelFactor);
  }

  fragColor = vec4(finalizeOutput(finalCol, uCameraPosAndExposure.w, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 17. THE APERTURE BODY SHADER (Milestone 3, single unit, zero discard)
 * ────────────────────────────────────────────────────────────────────────── */
export const APERTURE_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aPartId;

${FRAME_GLOBALS_UBO}
uniform highp vec3 uLocalPos;
uniform highp float uYaw;
uniform highp float uPrismAngle;
uniform highp float uShutterClose;
uniform mediump float uLockGlow;

out highp vec3 vLocalPos;
out vec3 vNormal;
out vec3 vColor;
out float vPrismGlow;

void main() {
  vec3 pos = aPosition;
  vec3 norm = aNormal;

  // partId 1 = spinning sodium-orange core prism (rotates around frame center Y = 4.6)
  if (aPartId > 0.5 && aPartId < 1.5) {
    vec3 rel = pos - vec3(0.0, 4.6, 0.0);
    float cp = cos(uPrismAngle);
    float sp = sin(uPrismAngle);
    pos = vec3(rel.x * cp + rel.z * sp, rel.y, -rel.x * sp + rel.z * cp) + vec3(0.0, 4.6, 0.0);
    norm = vec3(norm.x * cp + norm.z * sp, norm.y, -norm.x * sp + norm.z * cp);
  } else if (aPartId > 1.5 && aPartId < 2.5) {
    // Left shutter plate slides inward +1.55m on SEVER
    pos.x += uShutterClose * 1.55;
  } else if (aPartId > 2.5) {
    // Right shutter plate slides inward -1.55m on SEVER
    pos.x -= uShutterClose * 1.55;
  }

  float sy = sin(uYaw);
  float cy = cos(uYaw);
  vec3 rotPos = vec3(pos.x * cy + pos.z * sy, pos.y, -pos.x * sy + pos.z * cy);
  vec3 rotNorm = vec3(norm.x * cy + norm.z * sy, norm.y, -norm.x * sy + norm.z * cy);

  vec3 localWorld = uLocalPos + rotPos;
  vLocalPos = localWorld;
  vNormal = normalize(rotNorm + vec3(0.0, 0.00001, 0.0));
  vColor = aColor;
  vPrismGlow = (aPartId > 0.5 && aPartId < 1.5) ? (0.45 + 1.85 * uLockGlow) : 0.0;

  gl_Position = uViewProj * vec4(localWorld, 1.0);
}
`;

export const APERTURE_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in vec3 vNormal;
in vec3 vColor;
in float vPrismGlow;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  vec3 N = normalize(vNormal + vec3(0.0, 0.00001, 0.0));
  vec3 L = normalize(uSunDirAndIntensity.xyz + vec3(0.0, 0.00001, 0.0));
  float ndl = max(dot(N, L), 0.0);
  vec3 lit = vColor * (uAmbientColor * 0.90 + uSunColor * uSunDirAndIntensity.w * (ndl * 0.85 + 0.12));

  if (vPrismGlow > 0.01) {
    lit += vec3(0.72, 0.16, 0.025) * vPrismGlow;
  }

  // Keep tall Aperture silhouette legible at 220-360m opening sightline
  highp float dist = length(vLocalPos - uCameraPosAndExposure.xyz);
  float fogAmt = 1.0 - exp(-pow(max(dist * uFogColorAndDensity.w * 0.82, 0.0001), 1.55));
  vec3 finalCol = mix(lit, uFogColorAndDensity.xyz, clamp(fogAmt * 0.85, 0.0, 1.0));
  // Exempt spinning sodium-orange core prism (vPrismGlow > 0.01) during Unraveling
  if (vPrismGlow <= 0.01) {
    finalCol = applyUnravelDesat(finalCol, uUnravelFactor);
  }

  fragColor = vec4(finalizeOutput(finalCol, uCameraPosAndExposure.w, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 18. THE APERTURE HAIRLINE BEAM SHADER (alpha-blended, zero discard)
 * ────────────────────────────────────────────────────────────────────────── */
export const APERTURE_BEAM_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition; // x in [-0.5, 0.5], z in [0, 1]

${FRAME_GLOBALS_UBO}
uniform highp vec3 uBeamStart;
uniform highp vec3 uBeamEnd;
uniform highp float uBeamWidth;

out highp float vEdge;
out highp float vAlong;

void main() {
  vec3 axis = uBeamEnd - uBeamStart;
  float len = max(length(axis), 0.001);
  vec3 fwd = axis / len;
  vec3 mid = mix(uBeamStart, uBeamEnd, aPosition.z);
  vec3 toCam = normalize(uCameraPosAndExposure.xyz - mid + vec3(0.0, 0.00001, 0.0));
  vec3 side = normalize(cross(fwd, toCam) + vec3(0.00001, 0.00001, 0.0));

  vec3 pos = mid + side * (aPosition.x * uBeamWidth);
  vEdge = abs(aPosition.x) * 2.0;
  vAlong = aPosition.z;
  gl_Position = uViewProj * vec4(pos, 1.0);
}
`;

export const APERTURE_BEAM_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp float vEdge;
in highp float vAlong;

${FRAME_GLOBALS_UBO}
uniform mediump float uBeamAlpha;
uniform mediump vec3 uBeamColor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  float core = pow(max(1.0 - vEdge, 0.0001), 1.8);
  float endFade = smoothstep(0.0, 0.04, vAlong) * (1.0 - smoothstep(0.96, 1.0, vAlong) * 0.25);
  float alpha = clamp(core * endFade * uBeamAlpha, 0.0, 1.0);
  vec3 glow = uBeamColor * (1.4 + core * 1.6);
  fragColor = vec4(finalizeOutput(glow, uCameraPosAndExposure.w, uOutputLinear, gl_FragCoord.xy), alpha);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 19. BEND DOMAIN & WALKABLE MIRRORED GLASS TERRAIN SHADERS
 *     (Default TERRAIN_FRAGMENT_SHADER remains 100% untouched / ZERO discard.)
 * ────────────────────────────────────────────────────────────────────────── */
export const TERRAIN_DOMAIN_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in highp vec3 vWorldPos;
in mediump vec3 vSmoothNormal;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform highp vec2 uPulseOriginXZ;
uniform highp float uPulseRadius;
uniform mediump float uPulseStrength;
uniform highp vec4 uBendDomain; // (localX, localZ, radius, alpha)
uniform mediump float uUnravelFactor;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  // Discard strictly inside the active Bend glass pool on overlapping 1-4 chunks only
  if (uBendDomain.w > 0.01) {
    highp float domDist = length(vLocalPos.xz - uBendDomain.xy);
    if (domDist < uBendDomain.z) {
      discard;
    }
  }

  highp vec3 uCameraPos = uCameraPosAndExposure.xyz;
  vec3 uSunDir = vec3(uSunDirAndIntensity.xyz);
  float uSunIntensity = float(uSunDirAndIntensity.w);
  vec3 uFogColor = vec3(uFogColorAndDensity.xyz);
  highp float uStepHeight = uPlayerLocalAndStep.w;
  highp vec3 uPlayerLocalPos = uPlayerLocalAndStep.xyz;
  float uExposure = float(uCameraPosAndExposure.w);

  vec3 smoothN = vec3(vSmoothNormal / (length(vSmoothNormal) + 1e-5));
  highp vec3 dpx = dFdx(vWorldPos);
  highp vec3 dpy = dFdy(vWorldPos);
  highp vec3 crossN = cross(dpx, dpy);
  highp float crossLen = length(crossN);
  vec3 flatN = vec3(crossN / (crossLen + 1e-5));
  if (dot(flatN, flatN) < 0.01) flatN = smoothN;
  // Discard vertical chunk perimeter skirts peeking inside the circular Bend pool rim
  if (uBendDomain.w > 0.01 && crossLen > 1e-6 && abs(flatN.y) < 0.22 && vWorldPos.y < -0.05) {
    highp float skirtDist = length(vLocalPos.xz - uBendDomain.xy);
    if (skirtDist < uBendDomain.z + 2.5) {
      discard;
    }
  }
  float gentleMask = smoothstep(0.68, 0.76, smoothN.y);
  vec3 N = normalize(mix(flatN, smoothN, gentleMask) + vec3(0.0, 1e-5, 0.0));

  highp vec3 viewVec = uCameraPos - vLocalPos;
  highp float viewDist = length(viewVec);
  vec3 V = vec3(viewVec / (viewDist + 1e-5));
  vec3 L = normalize(uSunDir + vec3(0.0, 1e-5, 0.0));
  vec3 H = normalize(L + V + vec3(0.0, 1e-5, 0.0));

  float g1 = valueNoise(vWorldPos.xz * 0.24);
  float g2 = valueNoise(vWorldPos.xz * 1.15);
  float microGrain = (g1 * 0.65 + g2 * 0.35) - 0.5;

  vec3 chalkAlbedo = vec3(0.71, 0.68, 0.62);
  vec3 cliffAlbedo = vec3(0.10, 0.115, 0.14);
  vec3 lichenSage = vec3(0.105, 0.128, 0.095);
  vec3 saltBasin = vec3(0.62, 0.60, 0.56);

  float slope = 1.0 - clamp(N.y, 0.0, 1.0);
  float elevNorm = clamp(float(vWorldPos.y) / 24.0, -0.35, 1.0);
  vec3 baseAlbedo = mix(chalkAlbedo, cliffAlbedo, smoothstep(0.09, 0.56, slope));
  baseAlbedo = mix(baseAlbedo, saltBasin, (1.0 - smoothstep(0.02, 0.14, abs(float(vWorldPos.y)))) * 0.6);
  baseAlbedo *= mix(1.0, 1.08, max(0.0, elevNorm) * 0.45);
  baseAlbedo *= mix(1.0, 0.36, smoothstep(-0.3, -3.5, float(vWorldPos.y)));
  baseAlbedo *= 1.0 + sin(float(vWorldPos.y) * 5.2 + float(vWorldPos.x) * 0.15) * 0.08 * smoothstep(0.18, 0.52, slope);
  baseAlbedo += vec3(microGrain * 0.04);

  float mossTurb = turbulence3(vWorldPos.xz * 0.065 + vec2(3.1, -7.4));
  float mossDetail = turbulence3(vWorldPos.xz * 0.28 - vec2(11.2, 5.8));
  float mossMask = smoothstep(0.74, 0.88, N.y)
    * smoothstep(0.28, 1.15, float(vWorldPos.y))
    * smoothstep(0.36, 0.64, mossTurb * 0.72 + mossDetail * 0.28);
  baseAlbedo = mix(baseAlbedo, lichenSage * 0.88, mossMask * 0.92);

  float hWorld = float(vWorldPos.y);
  float wetBand = (1.0 - smoothstep(0.0, 0.45, max(0.0, hWorld))) * smoothstep(-0.14, 0.01, hWorld);
  float wetFactor = clamp(wetBand * (0.80 + 0.36 * valueNoise(vWorldPos.xz * 0.55 + vec2(2.3, -4.1))), 0.0, 1.0);
  float bankSlope = smoothstep(0.005, 0.052, 1.0 - clamp(smoothN.y, 0.0, 1.0));
  baseAlbedo *= mix(1.0, 0.34, wetFactor * 0.90 * mix(0.28, 1.0, bankSlope));

  // Bleached chalk glass-rim fracture lip right outside uBendDomain.z
  if (uBendDomain.w > 0.01) {
    highp float domDist = length(vLocalPos.xz - uBendDomain.xy);
    float rimEdge = 1.0 - smoothstep(0.0, 2.2, float(domDist - uBendDomain.z));
    baseAlbedo = mix(baseAlbedo, vec3(0.84, 0.82, 0.78), rimEdge * uBendDomain.w * 0.75);
  }

  highp float stepPhase = vWorldPos.y / uStepHeight;
  highp float terraceDist = abs(fract(stepPhase - 0.5) - 0.5);
  highp float fwStep = max(fwidth(stepPhase), 0.0012);
  float terraceEdge = 1.0 - smoothstep(0.0, float(fwStep * 2.1), float(terraceDist));
  float edgeDistFade = 1.0 - smoothstep(45.0, 220.0, float(viewDist));
  float edgeWear = clamp(terraceEdge * 0.65 * smoothstep(0.18, 0.72, abs(hWorld)) * edgeDistFade, 0.0, 1.0);

  highp vec2 dPlayer = vLocalPos.xz - uPlayerLocalPos.xz;
  float pDist = float(length(dPlayer));
  float pHeightFade = clamp(1.0 - max(0.0, float(uPlayerLocalPos.y - vLocalPos.y)) * 0.18, 0.16, 1.0);
  float playerShadow = ((1.0 - smoothstep(0.24, 0.68, pDist)) * 0.44 + (1.0 - smoothstep(0.32, 1.32, pDist)) * 0.34) * pHeightFade;
  float aoFactor = 1.0 - clamp(playerShadow, 0.0, 0.88);

  float NdotL = max(dot(N, L), 0.0);
  float directLight = smoothstep(0.0, 0.92, NdotL);
  vec3 hemiAmbient = max(uAmbientColor * mix(0.65, 1.32, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)), vec3(0.04));
  vec3 litColor = max(baseAlbedo, vec3(0.04)) * (hemiAmbient + uSunColor * directLight * uSunIntensity) * aoFactor;

  float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 4.0);
  float wetSpec = pow(max(dot(N, H), 0.0001), 56.0) * wetFactor * (0.42 + 0.48 * directLight);
  litColor += uSunColor * (wetSpec * 0.65 + edgeWear * (0.14 + 0.26 * directLight + 0.20 * fresnel));

  if (uPulseStrength > 0.001) {
    highp float pulseDist = length(vWorldPos.xz - uPulseOriginXZ);
    float mainRing = 1.0 - smoothstep(0.0, 5.5, float(abs(pulseDist - uPulseRadius)));
    float causewayMask = smoothstep(0.04, 0.25, hWorld) * (1.0 - smoothstep(0.95, 1.85, hWorld)) * (1.0 - smoothstep(0.14, 0.34, slope));
    litColor += mix(vec3(0.55, 0.23, 0.17), vec3(0.89, 0.87, 0.82), mainRing) * mainRing * causewayMask * uPulseStrength * 0.85;
  }

  vec3 horizonGlow = uFogColor + uSunColor * (vFogData.y * 0.16);
  vec3 finalLinear = applyUnravelDesat(mix(litColor, horizonGlow, vFogData.x), uUnravelFactor);
  fragColor = vec4(finalizeOutput(finalLinear, uExposure, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

export const TERRAIN_GLASS_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in highp vec3 vWorldPos;
in mediump vec3 vSmoothNormal;
in mediump vec2 vFogData;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform highp vec4 uBendDomain;        // (localX, localZ, radius, alpha)
uniform mediump float uFractureProg;   // 0..1 contracting chalk ring during BREACH_LOCK
uniform sampler2D uReflectionTex;
uniform int uHasReflection;
uniform highp vec2 uViewportSize;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  highp float domDist = length(vLocalPos.xz - uBendDomain.xy);
  if (domDist >= uBendDomain.z || uBendDomain.w <= 0.01) {
    discard;
  }
  // Discard vertical chunk perimeter skirts (their vertex normal lies upward while geometric normal is horizontal)
  highp vec3 geoN = cross(dFdx(vWorldPos), dFdy(vWorldPos));
  highp float geoLen = length(geoN);
  if (geoLen > 1e-6 && abs(geoN.y / geoLen) < 0.22) {
    discard;
  }

  vec3 N = normalize(vSmoothNormal + vec3(0.0, 0.00001, 0.0));
  vec3 V = normalize(uCameraPosAndExposure.xyz - vLocalPos + vec3(0.0, 0.00001, 0.0));
  float ndv = clamp(max(dot(N, V), 0.0), 0.0, 1.0);
  float fresnel = pow(max(1.0 - ndv, 0.0001), 3.2);

  // Sample existing 0.25x PlanarPass reflection texture (zero new FBOs)
  highp vec2 screenUv = clamp(gl_FragCoord.xy / max(uViewportSize, vec2(1.0)), vec2(0.002), vec2(0.998));
  vec3 reflCol = vec3(0.56, 0.59, 0.62);
  if (uHasReflection == 1) {
    highp vec2 warpUv = clamp(vec2(screenUv.x, 1.0 - screenUv.y) + N.xz * 0.018, vec2(0.002), vec2(0.998));
    reflCol = texture(uReflectionTex, warpUv).rgb;
  }

  // Hairline architectural elevation contour lines (every 1.2m)
  highp float contourCoord = vWorldPos.y / 1.2;
  highp float contourFw = max(fwidth(contourCoord), 0.004);
  highp float contourDist = abs(fract(contourCoord - 0.5) - 0.5) / contourFw;
  float contourLine = 1.0 - clamp(float(contourDist), 0.0, 1.0);

  // Pool outer chalk-rimmed edge
  float edgeNorm = float(domDist / max(uBendDomain.z, 1.0));
  float poolRim = smoothstep(0.90, 0.998, edgeNorm);

  // Contracting stark bleached-chalk fracture ring during BREACH_LOCK
  float fractureRing = 0.0;
  if (uFractureProg > 0.005) {
    float targetR = mix(0.96, 0.14, clamp(uFractureProg, 0.0, 1.0));
    fractureRing = (1.0 - smoothstep(0.0, 0.045, abs(edgeNorm - targetR))) * (0.6 + 0.4 * sin(uWorldOriginAndTime.w * 18.0));
    // Secondary radial tension cracks
    float ang = atan(float(vLocalPos.z - uBendDomain.y), float(vLocalPos.x - uBendDomain.x));
    float spoke = smoothstep(0.965, 0.995, abs(sin(ang * 9.0))) * smoothstep(targetR, 0.95, edgeNorm);
    fractureRing = max(fractureRing, spoke * 0.72 * uFractureProg);
  }

  vec3 glassTint = mix(vec3(0.032, 0.052, 0.072), reflCol, 0.42 + 0.50 * fresnel);
  vec3 chalk = vec3(0.92, 0.90, 0.86);
  vec3 col = glassTint + uSunColor * fresnel * 0.24;
  col = mix(col, chalk, clamp(contourLine * 0.42 + poolRim * 0.72 + fractureRing * 0.92, 0.0, 1.0));

  vec3 fogTarget = uFogColorAndDensity.xyz;
  col = mix(col, fogTarget, clamp(vFogData.x * 0.68, 0.0, 0.90));

  // Translucent dark-mirror glass shell with softly feathered outer rim
  float edgeFeather = 1.0 - smoothstep(0.95, 1.0, edgeNorm);
  float alpha = clamp((0.30 + fresnel * 0.36 + contourLine * 0.24 + poolRim * 0.52 + fractureRing * 0.65) * uBendDomain.w * edgeFeather, 0.0, 0.94);
  fragColor = vec4(finalizeOutput(col, uCameraPosAndExposure.w, uOutputLinear, gl_FragCoord.xy), alpha);
}
`;

export const BEND_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aPartId;

${FRAME_GLOBALS_UBO}
uniform highp vec4 uBendSpine[8]; // .xyz = local node pos, .w = unwrapped roll angle (rad)
uniform highp vec3 uBendUp[8];    // parallel-transported twist-free reference up per node
uniform highp vec4 uBendAnim;     // .x = tailPhase, .y = scale, .z = coreGlow (0..1), .w = wingletFlare (0..1)

out highp vec3 vLocalPos;
out vec3 vNormal;
out vec3 vColor;
out float vPartId;
out float vCoreGlow;
out float vWingletFlare;

vec4 sampleSpine(float f) {
  float fc = clamp(f, 0.0, 7.0);
  int i0 = int(floor(fc));
  int i1 = min(i0 + 1, 7);
  float t = fc - float(i0);
  return mix(uBendSpine[i0], uBendSpine[i1], t);
}

vec3 sampleSpineUp(float f) {
  float fc = clamp(f, 0.0, 7.0);
  int i0 = int(floor(fc));
  int i1 = min(i0 + 1, 7);
  float t = fc - float(i0);
  return mix(uBendUp[i0], uBendUp[i1], t);
}

void main() {
  vec3 p = aPosition;
  vec3 n = aNormal;

  // Flare floating porcelain winglet vanes outward & upward on warning/barrel-roll/lens-song
  if (aPartId > 0.5 && aPartId < 1.5 && abs(p.x) > 4.4 && p.z < 14.0) {
    float sgn = p.x >= 0.0 ? 1.0 : -1.0;
    p.x += sgn * uBendAnim.w * 2.1;
    p.y += uBendAnim.w * 1.65;
  }

  // Trailing rust cables: root stays locked at 0.000m (aPartId = 3.0), flutter ramps quadratically to tip (3.45)
  float wave = uBendAnim.x - p.z * 0.14;
  if (aPartId > 2.5) {
    float tipW = clamp((aPartId - 3.0) / 0.45, 0.0, 1.0);
    float flutterW = tipW * tipW;
    p.x += sin(wave * 1.45) * (0.28 + uBendAnim.w * 0.24) * flutterW;
    p.y += cos(wave * 1.15) * (0.22 + uBendAnim.w * 0.20) * flutterW;
  }

  // Map hull Z (+27.3 prow .. -27.3 fluke) to normalized 8-node spine coordinate [0..7]
  // Vertices behind the fluke tip (-27.3) extrapolate cleanly along -tangent
  float spineT = clamp((27.3 - p.z) / 54.6, 0.0, 1.0);
  float tailOverhang = max(0.0, -27.3 - p.z);
  float fIdx = spineT * 7.0;
  vec4 node = sampleSpine(fIdx);
  vec4 nodeAhead = sampleSpine(max(0.0, fIdx - 0.18));
  vec4 nodeBehind = sampleSpine(min(7.0, fIdx + 0.18));

  vec3 tangent = normalize(nodeAhead.xyz - nodeBehind.xyz + vec3(0.0, 0.0, 0.0001));
  vec3 upHint = sampleSpineUp(fIdx);
  // Project upHint strictly orthogonal to tangent for twist-free right-handed basis (det = +1)
  vec3 upProj = upHint - tangent * dot(upHint, tangent);
  if (dot(upProj, upProj) < 1e-6) {
    upProj = abs(tangent.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
    upProj = upProj - tangent * dot(upProj, tangent);
  }
  upHint = normalize(upProj);
  vec3 rightBase = normalize(cross(upHint, tangent));
  vec3 upBase = normalize(cross(tangent, rightBase));

  // Unwrapped corkscrew barrel-roll ripple stored in spine node .w
  float cr = cos(node.w);
  float sr = sin(node.w);
  vec3 right = rightBase * cr + upBase * sr;
  vec3 up = -rightBase * sr + upBase * cr;

  float s = uBendAnim.y;
  highp vec3 finalLocal = node.xyz - tangent * (tailOverhang * s) + right * (p.x * s) + up * (p.y * s);
  vec3 worldN = normalize(right * n.x + up * n.y + tangent * n.z + vec3(0.0, 0.00001, 0.0));

  vLocalPos = finalLocal;
  vNormal = worldN;
  vColor = aColor;
  vPartId = aPartId;
  vCoreGlow = uBendAnim.z;
  vWingletFlare = uBendAnim.w;

  gl_Position = uViewProj * vec4(finalLocal, 1.0);
}
`;

export const BEND_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in highp vec3 vLocalPos;
in vec3 vNormal;
in vec3 vColor;
in float vPartId;
in float vCoreGlow;
in float vWingletFlare;

${FRAME_GLOBALS_UBO}
uniform mediump vec3 uSunColor;
uniform mediump vec3 uAmbientColor;
uniform mediump float uDepthTint; // 0..1 deeper murky mist silhouette for Deep Glider
uniform mediump float uUnravelFactor;
uniform mediump float uClipY;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  if (uClipY > -1e6 && vLocalPos.y < uClipY) discard;
  vec3 N = normalize(vNormal + vec3(0.0, 0.00001, 0.0));
  vec3 L = normalize(uSunDirAndIntensity.xyz + vec3(0.0, 0.00001, 0.0));
  vec3 V = normalize(uCameraPosAndExposure.xyz - vLocalPos + vec3(0.0, 0.00001, 0.0));

  float ndl = max(dot(N, L), 0.0);
  float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 2.8);
  vec3 lit = vColor * (uAmbientColor * 0.85 + uSunColor * uSunDirAndIntensity.w * (ndl * 0.96 + 0.14));

  // Bleached porcelain prow catches crisp rim; octagonal inner core glows #E2DDD2 -> #D96B27
  if (vPartId > 0.5 && vPartId < 1.5) {
    lit += vec3(0.84, 0.82, 0.76) * (0.10 + fresnel * 0.34 + vWingletFlare * 0.16);
  } else if (vPartId > 1.5 && vPartId < 2.5) {
    vec3 restCore = vec3(0.76, 0.73, 0.67);   // linear #E2DDD2 resting porcelain glow
    vec3 alertCore = vec3(0.72, 0.15, 0.02);  // linear #D96B27 sodium-orange irritation glow
    vec3 coreCol = mix(restCore, alertCore, clamp(vCoreGlow, 0.0, 1.0));
    lit = mix(lit, coreCol * (1.08 + vCoreGlow * 0.45), 0.88);
  } else if (vPartId > 2.5) {
    lit += vec3(0.24, 0.06, 0.03) * (0.28 + fresnel * 0.25);
  } else {
    lit += vec3(0.18, 0.23, 0.28) * fresnel * 0.20;
  }

  vec3 abyssTint = vec3(0.035, 0.052, 0.072);
  lit = mix(lit, abyssTint, clamp(uDepthTint * 0.32, 0.0, 0.36));

  highp float dist = length(vLocalPos - uCameraPosAndExposure.xyz);
  float fogAmt = 1.0 - exp(-pow(max(dist * uFogColorAndDensity.w * 0.50, 0.0001), 1.45));
  vec3 finalCol = applyUnravelDesat(mix(lit, uFogColorAndDensity.xyz, clamp(fogAmt * 0.82, 0.0, 0.94)), uUnravelFactor);
  fragColor = vec4(finalizeOutput(finalCol, uCameraPosAndExposure.w, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

export const BEND_DROPLET_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec4 aInstance; // (localX, localY, localZ, scale)

${FRAME_GLOBALS_UBO}

out mediump float vScale;
out highp float vLocalY;

void main() {
  vec3 pos = aInstance.xyz + aPosition * aInstance.w;
  vScale = aInstance.w;
  vLocalY = pos.y;
  gl_Position = uViewProj * vec4(pos, 1.0);
}
`;

export const BEND_DROPLET_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in mediump float vScale;
in highp float vLocalY;

${FRAME_GLOBALS_UBO}
uniform mediump float uClipY;
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  if (uClipY > -1e6 && vLocalY < uClipY) discard;
  vec3 chalk = vec3(0.84, 0.86, 0.88);
  fragColor = vec4(finalizeOutput(chalk, uCameraPosAndExposure.w, uOutputLinear, gl_FragCoord.xy), 1.0);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * 20. DECELERATING CHALK-AMBER TRACER SLUGS (1 instanced draw call, 0 discard)
 * ────────────────────────────────────────────────────────────────────────── */
export const TRACER_VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;
precision mediump int;

layout(location = 0) in vec2 aQuad;         // x in [-0.5, 0.5], y in [0, 1] (0=tip, 1=tail)
layout(location = 1) in vec4 aInstPosWidth; // .xyz = local tip pos, .w = halfWidth
layout(location = 2) in vec4 aInstTailHeat; // .xyz = tail offset vector (backward), .w = 0..1 heat

${FRAME_GLOBALS_UBO}

out mediump float vAlong;
out mediump float vHeat;
out mediump float vEdge;

void main() {
  vec3 tailVec = aInstTailHeat.xyz;
  float len = max(length(tailVec), 0.001);
  vec3 dir = tailVec / len;
  vec3 posOnSpine = aInstPosWidth.xyz + tailVec * aQuad.y;
  vec3 toCam = normalize(uCameraPosAndExposure.xyz - posOnSpine + vec3(0.0, 0.00001, 0.0));
  vec3 rawSide = cross(dir, toCam);
  vec3 side = length(rawSide) > 0.025
    ? normalize(rawSide)
    : normalize(cross(dir, abs(dir.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));

  float taper = mix(1.0, 0.36, aQuad.y);
  vec3 finalLocal = posOnSpine + side * (aQuad.x * aInstPosWidth.w * taper);

  vAlong = aQuad.y;
  vHeat = aInstTailHeat.w;
  vEdge = abs(aQuad.x) * 2.0;
  gl_Position = uViewProj * vec4(finalLocal, 1.0);
}
`;

export const TRACER_FRAGMENT_SHADER = /* glsl */ `#version 300 es
precision mediump float;
precision mediump int;

in mediump float vAlong;
in mediump float vHeat;
in mediump float vEdge;

${FRAME_GLOBALS_UBO}
uniform int uOutputLinear;

out vec4 fragColor;

${SHARED_GLSL_COMMON}

void main() {
  // High-contrast dark-rust edge framing sodium-amber tail and chalk-gold tip (readable on Chalk Haze & Dusk)
  vec3 chalkCore = vec3(1.0, 0.88, 0.56) * 1.45;
  vec3 amberTail = vec3(0.95, 0.28, 0.03) * 1.75;
  vec3 inkEdge = vec3(0.14, 0.04, 0.02);
  float tailMix = smoothstep(0.04, 0.52, vAlong);
  float coreMask = smoothstep(0.85, 0.25, vEdge);
  vec3 flameCol = mix(chalkCore, amberTail, tailMix);
  vec3 col = mix(inkEdge, flameCol, coreMask);
  float edgeFade = smoothstep(1.0, 0.72, vEdge);
  float alpha = clamp((1.0 - vAlong * 0.42) * edgeFade * max(vHeat, 0.80), 0.0, 1.0);
  fragColor = vec4(finalizeOutput(col, uCameraPosAndExposure.w, uOutputLinear, gl_FragCoord.xy), alpha);
}
`;

/* ──────────────────────────────────────────────────────────────────────────
 * Shader compilation & program linking utilities
 * ────────────────────────────────────────────────────────────────────────── */
function formatNumberedSource(source: string): string {
  const lines = source.split('\n');
  let out = '';
  for (let i = 0; i < lines.length; i++) {
    out += `${String(i + 1).padStart(3, '0')}: ${lines[i]}\n`;
  }
  return out;
}

export function compileShader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string
): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) {
    throw new Error('Failed to create WebGL2 shader object.');
  }
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) || 'Unknown shader compile error';
    const label = type === gl.VERTEX_SHADER ? 'VERTEX' : 'FRAGMENT';
    console.error(`[BabylEngine] ${label} shader compile error:\n${info}\n${formatNumberedSource(source)}`);
    gl.deleteShader(shader);
    throw new Error(`Shader compile error (${label}): ${info}`);
  }
  return shader;
}

export function createProgram(
  gl: WebGL2RenderingContext,
  vertexSrc: string,
  fragmentSrc: string
): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertexSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragmentSrc);
  const program = gl.createProgram();
  if (!program) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error('Failed to create WebGL2 program object.');
  }
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  // Delete intermediate shader objects immediately after linking
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(program) || 'Unknown program link error';
    gl.deleteProgram(program);
    throw new Error(`Program link error: ${info}`);
  }
  return program;
}
