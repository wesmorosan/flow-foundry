/* Volume Atlas renderer. Coordinates, palette indices and cell sizes are those
   of the source VOX. No triangle mesh is generated. Cameras use Z-up. */
(() => {
  "use strict";

  const patchLighting = globalThis.AtlasPatchLighting;

  const vertexSource = `#version 300 es
    precision highp float;
    out vec2 uv;
    void main() {
      vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
      uv = p;
      gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    }`;

  const traceSource = `#version 300 es
    precision highp float;
    precision highp int;
    precision highp usampler3D;
    precision highp sampler3D;
    uniform usampler3D pageTable, brickData;
    uniform sampler2D materials, history;
    uniform sampler3D probes;
    uniform ivec3 boundsLo, boundsHi;
    uniform vec4 sphere;
    uniform vec3 eye, forward, right, up, sun, sky, sunColor;
    uniform vec2 resolution;
    uniform float tanHalfFov, exposure;
    uniform int sampleIndex, style;
    uniform bool moving, useProbes, usePatches, lowPrecision;
    in vec2 uv;
    out vec4 result;

    struct Hit { float t; vec3 n; ivec3 cell; int mat; int work; };
    const float INF = 1e20;

    vec3 srgbToLinear(vec3 c) {
      return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(.04045), c));
    }
    uint hashBits(uint a) {
      a = (a ^ (a >> 16u)) * 0x7feb352du;
      a = (a ^ (a >> 15u)) * 0x846ca68bu;
      return a ^ (a >> 16u);
    }
    float rand(uint a) { return float(hashBits(a) >> 8u) * (1.0 / 16777216.0); }
    vec3 safeDirection(vec3 d) {
      return mix(vec3(-1.), vec3(1.), greaterThanEqual(d,vec3(0.))) * max(abs(d), vec3(1e-8));
    }
    vec3 minAxis(vec3 v) {
      if (v.x <= v.y && v.x <= v.z) return vec3(1,0,0);
      if (v.y <= v.z) return vec3(0,1,0);
      return vec3(0,0,1);
    }
    int fetchMat(uint page, ivec3 p) {
      ivec3 local = p & 7;
      int address = (int(page)-1)*512 + local.x + 8*local.y + 64*local.z;
      return int(texelFetch(brickData, ivec3(address & 255, (address >> 8) & 255, address >> 16), 0).r);
    }
    bool removed(ivec3 cell) {
      vec3 v = vec3(cell)+.5-sphere.xyz;
      return sphere.w > 0.0 && dot(v,v) <= sphere.w*sphere.w;
    }

    // One large DDA step per empty 8^3 page. Within resident pages, step
    // in unit cells until the ray leaves the page. A boundary normal survives
    // transitions between the two levels and is also correct on a section cut.
    Hit trace(vec3 origin, vec3 dir, float distanceLimit) {
      Hit h = Hit(-1., vec3(0), ivec3(0), 0, 0);
      if (any(lessThanEqual(boundsHi,boundsLo))) return h;
      vec3 rd = safeDirection(dir), inv = 1. / rd;
      vec3 stepSign = sign(rd), positive = max(stepSign,vec3(0));
      vec3 a = (vec3(boundsLo)-origin)*inv, b=(vec3(boundsHi)-origin)*inv;
      vec3 enter=min(a,b), leave=max(a,b);
      float t0=max(max(enter.x,enter.y),enter.z), t1=min(distanceLimit,min(min(leave.x,leave.y),leave.z));
      float t=max(t0,0.);
      if (t >= t1) return h;
      vec3 n=-minAxis(-enter)*stepSign;
      // At up to 256 pages along each axis a ray can cross at most 766.
      for (int walk=0; walk<772; ++walk) {
        if (t >= t1-.00005) break;
        ivec3 cell = clamp(ivec3(floor(origin+(t+.00065)*rd)),boundsLo,boundsHi-1);
        ivec3 brick = cell >> 3;
        vec3 nextPage = ((vec3(brick)+positive)*8.0-origin)*inv;
        float exitPage = min(nextPage.x,min(nextPage.y,nextPage.z));
        uint page=texelFetch(pageTable,brick,0).r;
        ++h.work;
        if (page != 0u) {
          vec3 farCorner=abs(vec3(brick*8)+4.-sphere.xyz)+4.;
          bool carvedPage = sphere.w>0. && dot(farCorner,farCorner)<=sphere.w*sphere.w;
          if (!carvedPage) {
            vec3 nextCell=(vec3(cell)+positive-origin)*inv;
            float cellT=t, exitT=min(t1,exitPage);
            for (int j=0;j<25;++j) {
              ++h.work;
              int mat=fetchMat(page,cell);
              if (mat != 0 && !removed(cell)) {
                h.t=cellT; h.n=n; h.cell=cell; h.mat=mat;
                return h;
              }
              float tn=min(nextCell.x,min(nextCell.y,nextCell.z));
              if (tn >= exitT-.0001) break;
              vec3 axis=minAxis(nextCell);
              // Cross all tied planes together. Choose one face for shading.
              vec3 moved=vec3(lessThanEqual(nextCell,vec3(tn+.000035)));
              n=-axis*stepSign;
              cell+=ivec3(moved*stepSign);
              nextCell+=moved*abs(inv);
              cellT=tn;
            }
          }
        }
        n=-minAxis(nextPage)*stepSign;
        t=max(exitPage,t+.00065);
      }
      return h;
    }

    ${patchLighting ? patchLighting.declarations : ""}

    void basis(vec3 n,out vec3 tangent,out vec3 bitangent) {
      tangent=normalize(cross(abs(n.z)<.95?vec3(0,0,1):vec3(0,1,0),n));
      bitangent=cross(n,tangent);
    }
    vec3 cosineDir(vec3 n,vec2 xi) {
      vec3 a,b; basis(n,a,b);
      float phi=6.2831853*xi.y, r=sqrt(xi.x);
      return r*(a*cos(phi)+b*sin(phi))+n*sqrt(1.-xi.x);
    }
    vec3 debugColor(Hit h,vec3 pos) {
      if (style==1) return h.n*.5+.5;
      if (style==2) {
        float f=clamp(log2(1.+float(h.work))/8.,0.,1.);
        return mix(mix(vec3(.035,.06,.18),vec3(.11,.76,.76),smoothstep(.15,.66,f)),
                   vec3(1.,.34,.10),smoothstep(.66,1.,f));
      }
      if (style==3) {
        ivec3 b=h.cell >> 3;
        uint seed=uint(b.x)*3613u+uint(b.y)*11027u+uint(b.z)*72551u;
        vec3 c=.23+.68*vec3(rand(seed),rand(seed+1u),rand(seed+2u));
        vec3 d=abs(fract(pos*.125+.5)-.5)*8.+abs(h.n)*10.;
        return mix(c*.42,c,smoothstep(.04,.40,min(d.x,min(d.y,d.z))))*(.78+.22*h.n.z);
      }
      return texelFetch(materials,ivec2(h.mat,0),0).rgb;
    }
    vec3 unpackLight(vec3 x) { return x/max(1e-4,1.-max(x.r,max(x.g,x.b))); }
    vec3 packLight(vec3 x) { return x/(1.+max(x.r,max(x.g,x.b))); }

    void main() {
      ivec2 pixel=ivec2(gl_FragCoord.xy);
      uint seed=uint(pixel.x)+65537u*uint(pixel.y);
      // A low-discrepancy temporal sequence with a separate per-pixel rotation.
      vec2 cp=vec2(rand(seed),rand(seed+521u));
      float si=float(sampleIndex);
      vec2 aa=sampleIndex==0?vec2(0.):fract(cp+si*vec2(.75487767,.56984029))-.5;
      vec2 ndc=(2.*(gl_FragCoord.xy+aa)-resolution)/resolution;
      vec3 rd=normalize(forward+tanHalfFov*(right*(ndc.x*resolution.x/resolution.y)+up*ndc.y));
      Hit h=trace(eye,rd,INF);
      vec3 outColor;
      if (h.mat==0) {
        float grad=clamp(.46+.39*ndc.y+.1*dot(rd,sun),0.,1.);
        vec3 bg=sky*(.66+.6*grad)+vec3(.004,.004,.006);
        outColor=style==0?srgbToLinear(bg)*1.25:srgbToLinear(bg);
        if(style==2 && h.work>0) outColor=srgbToLinear(debugColor(h,vec3(0)));
      } else {
        vec3 p=eye+rd*h.t;
        if (style != 0) outColor=srgbToLinear(debugColor(h,p));
        else {
          vec4 material=texelFetch(materials,ivec2(h.mat,0),0);
          vec3 albedo=srgbToLinear(material.rgb);
          vec3 n=h.n, start=p+n*.004;
          vec2 lightSample=fract(cp.yx+si*vec2(.61803399,.41421356));
          vec3 ta,tb; basis(sun,ta,tb);
          float angle=6.2831853*lightSample.y;
          vec3 lightDir=normalize(sun+.045*sqrt(lightSample.x)*(ta*cos(angle)+tb*sin(angle)));
          float direct=max(0.,dot(n,lightDir));
          if (direct>0.) {
            Hit blocker=trace(start,lightDir,INF);
            if (blocker.mat!=0) direct=0.;
          }
          vec3 bounced=vec3(0);
          float ao=1.;
          if (!moving) {
            vec2 xi=fract(vec2(rand(seed+924u),rand(seed+12465u))+si*vec2(.81917251,.61803399));
            Hit nearHit=trace(start,cosineDir(n,xi),38.);
            if (nearHit.mat!=0) {
              float proximity=exp(-nearHit.t/15.);
              ao=1.-.78*proximity;
              vec4 other=texelFetch(materials,ivec2(nearHit.mat,0),0);
              bounced=srgbToLinear(other.rgb)*proximity*(.09+(usePatches?0.:.30*other.a));
            }
          }
          // Per-cell palette variation stays locked to geometry as the camera moves.
          uint v=uint(h.cell.x)*7283u+uint(h.cell.y)*73529u+uint(h.cell.z)*702983u;
          float grain=.985+.03*rand(v);
          vec3 ambient=mix(vec3(.42,.37,.38),vec3(.76,.87,1.05),.5+.5*n.z)*.74;
          vec3 local=vec3(0);
          if(useProbes) {
            vec3 coordinate=(p+n*1.5)/(8.*vec3(textureSize(probes,0)));
            local=texture(probes,coordinate).rgb;
          }
          vec3 incident=local*2.15;
          ${patchLighting ? `if(usePatches) incident=local*.38+${patchLighting.shade};` : ""}
          vec3 lighting=ambient*ao+direct*sunColor*1.62+bounced+incident;
          outColor=albedo*(grain*lighting+3.7*material.a)*exposure;
        }
      }
      if (sampleIndex>0) {
        vec3 old=texelFetch(history,pixel,0).rgb;
        if (lowPrecision) old=unpackLight(old);
        outColor=mix(old,outColor,1./(si+1.));
      }
      result=vec4(lowPrecision?packLight(outColor):outColor,1);
    }`;

  const postHeader = `#version 300 es
    precision highp float;
    uniform sampler2D source;
    uniform bool lowPrecision;
    in vec2 uv;
    out vec4 result;
    vec3 unpackLight(vec3 x) { return x/max(1e-4,1.-max(x.r,max(x.g,x.b))); }
    vec3 colorAt(vec2 coord) {
      vec3 value=texture(source,coord).rgb;
      return lowPrecision?unpackLight(value):value;
    }`;
  const bloomSource = postHeader + `
    uniform vec2 texel;
    void main() {
      vec3 glow=vec3(0);
      float weight=0.;
      for(int i=-5;i<=5;++i){
        float x=float(i), w=exp(-x*x*.12);
        vec3 c=colorAt(uv+vec2(x*2.6*texel.x,0.));
        float peak=max(c.r,max(c.g,c.b));
        glow+=c*(max(peak-1.25,0.)/max(peak,.0001))*w;
        weight+=w;
      }
      result=vec4(min(glow/weight*.33,vec3(1)),1);
    }`;
  const presentSource = postHeader + `
    uniform sampler2D bloom;
    uniform vec2 texel;
    uniform bool beauty;
    vec3 toSrgb(vec3 c) {
      return mix(c*12.92,1.055*pow(max(c,vec3(0)),vec3(1./2.4))-.055,step(vec3(.0031308),c));
    }
    void main(){
      vec3 c=colorAt(uv);
      if(beauty){
        vec3 b=vec3(0); float wsum=0.;
        for(int i=-5;i<=5;++i){
          float x=float(i),w=exp(-x*x*.12);
          b+=texture(bloom,uv+vec2(0.,x*2.6*texel.y)).rgb*w;
          wsum+=w;
        }
        c+=.55*b/wsum;
        c*=1.-.095*smoothstep(.15,1.36,length((uv-.5)*2.));
        c=clamp((c*(2.51*c+.03))/(c*(2.43*c+.59)+.14),0.,1.);
      }
      result=vec4(toSrgb(c),1);
    }`;

  function createProgram(gl, fragment) {
    const program = gl.createProgram();
    const shaders = [];
    try {
      for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragment]]) {
        const shader = gl.createShader(type);
        shaders.push(shader);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
        gl.attachShader(program, shader);
      }
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
      const u = {};
      const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < count; i++) {
        const name = gl.getActiveUniform(program, i).name;
        u[name] = gl.getUniformLocation(program, name);
      }
      return {program, u};
    } catch (e) {
      gl.deleteProgram(program);
      throw e;
    } finally {
      shaders.forEach(s => gl.deleteShader(s));
    }
  }

  function normalized(v) {
    const len = Math.hypot(...v);
    if (!Number.isFinite(len) || len < 1e-8) throw Error("Invalid camera direction.");
    return v.map(n => n / len);
  }
  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  function cameraAxes(eye, target) {
    const forward = normalized(target.map((v, i) => v - eye[i]));
    const right = normalized(cross(forward, Math.abs(forward[2]) > .9999 ? [0, 1, 0] : [0, 0, 1]));
    return {forward, right, up: cross(right, forward)};
  }
  function clipBounds(dims, fraction, axis) {
    const lo = [0, 0, 0], hi = dims.slice();
    const k = ["x", "y", "z"].indexOf(String(axis).replace("-", ""));
    if (k >= 0) {
      const count = Math.round(dims[k] * Math.min(1, Math.max(0, fraction)));
      if (axis[0] === "-")
        lo[k] = dims[k] - count;
      else
        hi[k] = count;
    }
    return {lo, hi};
  }

  class AtlasRenderer {
    constructor(canvas) {
      const gl = canvas.getContext("webgl2", {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: true,
        powerPreference: "high-performance"
      });
      if (!gl)
        throw Error(
            "This viewer needs WebGL 2. Enable hardware acceleration or open it in a WebGL 2 browser.");
      this.gl = gl;
      this.canvas = canvas;
      this.floatAccumulation = !!gl.getExtension("EXT_color_buffer_float");
      this.traceProgram = createProgram(gl, traceSource);
      this.blurProgram = createProgram(gl, bloomSource);
      this.displayProgram = createProgram(gl, presentSource);
      this.fbo = gl.createFramebuffer();
      this.vao = gl.createVertexArray();
      this.worldTextures = [];
      this.targets = [];
      this.key = null;
      this.samples = 0;
      this.w = 0;
      this.h = 0;
      this.frameCap = 64;
    }
    reset() {
      this.key = null;
      this.samples = 0;
    }
    _texture(target, filter) {
      const gl = this.gl, tex = gl.createTexture();
      gl.bindTexture(target, tex);
      gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, filter);
      for (const wrap
               of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T,
                   ...(target === gl.TEXTURE_3D ? [gl.TEXTURE_WRAP_R] : [])])
        gl.texParameteri(target, wrap, gl.CLAMP_TO_EDGE);
      return tex;
    }
    setScene(scene) {
      const gl = this.gl;
      const {dims, indirection, atlas, palette, probes} = scene;
      if (!dims || dims.length !== 3 || !Array.from(dims).every(n => Number.isInteger(n) && n > 0))
        throw Error("Invalid voxel dimensions.");
      const bd = Array.from(dims, n => Math.ceil(n / 8));
      const records = atlas?.length / 512, max3d = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
      if (!(indirection instanceof Uint16Array) || indirection.length !== bd[0] * bd[1] * bd[2] ||
          !(atlas instanceof Uint8Array) || !Number.isInteger(records) || records > 65535 ||
          !(palette instanceof Uint8Array) || palette.length !== 1024 ||
          (probes && (!(probes instanceof Uint8Array) || probes.length !== indirection.length * 3)))
        throw Error("The scene brick table, atlas or palette is malformed.");
      const layers = Math.max(1, Math.ceil(atlas.length / 65536));
      if (Math.max(256, ...bd, layers) > max3d || Math.max(...bd) > 256)
        throw Error("This volume exceeds the supported brick-table dimensions.");
      for (const page of indirection)
        if (page > records) throw Error("Missing brick record.");
      const padded = new Uint8Array(65536 * layers);
      padded.set(atlas);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      const made = [];
      const three = (size, internal, fmt, type, data, filter) => {
        const tex = this._texture(gl.TEXTURE_3D, filter);
        made.push(tex);
        gl.texImage3D(gl.TEXTURE_3D, 0, internal, ...size, 0, fmt, type, data);
      };
      three(bd, gl.R16UI, gl.RED_INTEGER, gl.UNSIGNED_SHORT, indirection, gl.NEAREST);
      three([256, 256, layers], gl.R8UI, gl.RED_INTEGER, gl.UNSIGNED_BYTE, padded, gl.NEAREST);
      made.push(this._texture(gl.TEXTURE_2D, gl.NEAREST));
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, palette);
      three(
          probes ? bd : [1, 1, 1], gl.RGB8, gl.RGB, gl.UNSIGNED_BYTE, probes || new Uint8Array(3), gl.LINEAR);
      const code = gl.getError();
      if (code !== gl.NO_ERROR) {
        made.forEach(t => gl.deleteTexture(t));
        throw Error("Voxel texture upload failed (WebGL " + code + ").");
      }
      let patch = null;
      try {
        patch = patchLighting ? patchLighting.upload(gl, scene) : null;
      } catch (err) {
        made.forEach(t => gl.deleteTexture(t));
        throw err;
      }
      if (this.patch) this.patch.dispose(gl);
      this.patch = patch;
      this.worldTextures.forEach(t => gl.deleteTexture(t));
      this.worldTextures = made;
      this.world = scene;
      this.bd = bd;
      this.reset();
    }
    _attach(texture) {
      const gl = this.gl;
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    }
    _resize(w, h) {
      const gl = this.gl;
      this.targets.forEach(t => gl.deleteTexture(t));
      this.targets = [];
      if (this.bloomTexture) gl.deleteTexture(this.bloomTexture);
      this.w = w;
      this.h = h;
      this.bw = Math.max(1, Math.ceil(w / 3));
      this.bh = Math.max(1, Math.ceil(h / 3));
      const make = (width, height, floating, filter) => {
        const tex = this._texture(gl.TEXTURE_2D, filter);
        gl.texImage2D(
            gl.TEXTURE_2D, 0, floating ? gl.RGBA16F : gl.RGBA8, width, height, 0, gl.RGBA,
            floating ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null);
        this._attach(tex);
        return tex;
      };
      let first = make(w, h, this.floatAccumulation, gl.NEAREST);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE && this.floatAccumulation) {
        gl.deleteTexture(first);
        this.floatAccumulation = false;
        first = make(w, h, false, gl.NEAREST);
      }
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
        throw Error("Could not allocate the render target. Try a smaller viewer window.");
      this.targets = [first, make(w, h, this.floatAccumulation, gl.NEAREST)];
      this.bloomTexture = make(this.bw, this.bh, false, gl.LINEAR);
      this.reset();
    }
    _bind(unit, target, t) {
      const gl = this.gl;
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(target, t);
    }
    render(options) {
      if (!this.world) throw Error("Select a volume first.");
      const gl = this.gl, w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      if (!w || !h) return 0;
      if (w !== this.w || h !== this.h) this._resize(w, h);
      const {
        eye,
        target,
        fov = 36,
        clip = 1,
        clipAxis = "z",
        carve = null,
        mode = "beauty",
        sun = [-.45, -.58, .85],
        sky = [.11, .16, .22],
        exposure = 1,
        quality = "still",
        sunColor = [1, .94, .84]
      } = options;
      const key = JSON.stringify(
          [eye, target, fov, clip, clipAxis, carve, mode, sun, sky, exposure, quality, sunColor]);
      if (this.key !== key) {
        this.samples = 0;
        this.key = key;
      }
      const limit = quality === "moving" ? 1 : this.frameCap;
      if (this.samples >= limit) return this.samples;
      const {forward, right, up} = cameraAxes(eye, target),
                             {lo, hi} = clipBounds(this.world.dims, clip, clipAxis);
      const {program, u} = this.traceProgram, index = this.samples,
                      style = ["beauty", "normals", "steps", "bricks", "material"].indexOf(mode);
      gl.bindVertexArray(this.vao);
      gl.disable(gl.BLEND);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.CULL_FACE);
      gl.viewport(0, 0, w, h);
      this._attach(this.targets[index & 1]);
      gl.useProgram(program);
      gl.uniform3iv(u.boundsLo, lo);
      gl.uniform3iv(u.boundsHi, hi);
      gl.uniform4fv(u.sphere, carve || [0, 0, 0, 0]);
      for (const [name, v] of Object.entries({eye, forward, right, up, sun: normalized(sun), sky, sunColor}))
        gl.uniform3fv(u[name], v);
      gl.uniform2f(u.resolution, w, h);
      gl.uniform1f(u.tanHalfFov, Math.tan(fov * Math.PI / 360));
      gl.uniform1f(u.exposure, exposure);
      gl.uniform1i(u.sampleIndex, index);
      gl.uniform1i(u.style, Math.max(0, style));
      gl.uniform1i(u.moving, quality === "moving");
      const original = clip >= 1 && !(carve && carve[3] > 0);
      gl.uniform1i(u.useProbes, !!this.world.probes && original);
      gl.uniform1i(u.usePatches || null, !!this.patch?.count && original && quality !== "moving");
      if (this.patch) this.patch.bind(gl, program, u, 5);
      gl.uniform1i(u.lowPrecision, !this.floatAccumulation);
      const [page, brick, palette, probes] = this.worldTextures;
      for (const [unit, name, targetType, texture] of [
               [0, "pageTable", gl.TEXTURE_3D, page], [1, "brickData", gl.TEXTURE_3D, brick],
               [2, "materials", gl.TEXTURE_2D, palette],
               [3, "history", gl.TEXTURE_2D, this.targets[1 - (index & 1)]],
               [4, "probes", gl.TEXTURE_3D, probes]]) {
        this._bind(unit, targetType, texture);
        gl.uniform1i(u[name], unit);
      }
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (style <= 0) {
        this._attach(this.bloomTexture);
        gl.viewport(0, 0, this.bw, this.bh);
        const b = this.blurProgram;
        gl.useProgram(b.program);
        this._bind(0, gl.TEXTURE_2D, this.targets[index & 1]);
        gl.uniform1i(b.u.source, 0);
        gl.uniform1i(b.u.lowPrecision, !this.floatAccumulation);
        gl.uniform2f(b.u.texel, 1 / w, 1 / h);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      const d = this.displayProgram;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, w, h);
      gl.useProgram(d.program);
      this._bind(0, gl.TEXTURE_2D, this.targets[index & 1]);
      this._bind(1, gl.TEXTURE_2D, this.bloomTexture);
      gl.uniform1i(d.u.source, 0);
      gl.uniform1i(d.u.bloom, 1);
      gl.uniform1i(d.u.lowPrecision, !this.floatAccumulation);
      gl.uniform1i(d.u.beauty, style <= 0);
      gl.uniform2f(d.u.texel, 1 / w, 1 / h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      return ++this.samples;
    }
    // Picking is deliberately independent of the last framebuffer. A cut/edit
    // can be picked correctly even on the first frame after a view change.
    pick(eye, target, fov, ndcX, ndcY, clip = 1, carve = null, clipAxis = "z") {
      if (!this.world) return null;
      const {dims, indirection, atlas} = this.world, {lo, hi} = clipBounds(dims, clip, clipAxis);
      if (lo.some((v, i) => v >= hi[i])) return null;
      const {forward, right, up} = cameraAxes(eye, target), k = Math.tan(fov * Math.PI / 360);
      const aspect = this.canvas.width / Math.max(1, this.canvas.height);
      const dir = normalized(forward.map((v, i) => v + k * (right[i] * ndcX * aspect + up[i] * ndcY)));
      let start = 0, end = Infinity;
      for (let i = 0; i < 3; i++) {
        if (Math.abs(dir[i]) < 1e-12) {
          if (eye[i] < lo[i] || eye[i] >= hi[i]) return null;
        } else {
          const a = (lo[i] - eye[i]) / dir[i], b = (hi[i] - eye[i]) / dir[i];
          start = Math.max(start, Math.min(a, b));
          end = Math.min(end, Math.max(a, b));
        }
      }
      if (start >= end) return null;
      const cell =
          eye.map((v, i) => Math.min(hi[i] - 1, Math.max(lo[i], Math.floor(v + (start + 1e-7) * dir[i]))));
      const next = cell.map(
          (v, i) => Math.abs(dir[i]) < 1e-12 ? Infinity : (v + (dir[i] > 0 ? 1 : 0) - eye[i]) / dir[i]);
      const delta = dir.map(v => 1 / Math.abs(v));
      const [bx, by] = this.bd;
      for (let t = start; t < end;) {
        const [x, y, z] = cell, page = indirection[(x >> 3) + bx * ((y >> 3) + by * (z >> 3))];
        if (page && atlas[(page - 1) * 512 + (x & 7) + (y & 7) * 8 + (z & 7) * 64]) {
          const center = cell.map(n => n + .5);
          if (!carve || Math.hypot(...center.map((v, i) => v - carve[i])) > carve[3]) return center;
        }
        t = Math.min(...next);
        if (t >= end - 1e-9) break;
        for (let i = 0; i < 3; i++)
          if (next[i] <= t + 1e-9) {
            cell[i] += Math.sign(dir[i]);
            next[i] += delta[i];
          }
      }
      return null;
    }
    dispose() {
      const gl = this.gl;
      if (this.patch) this.patch.dispose(gl);
      [...this.targets, ...this.worldTextures, this.bloomTexture].filter(Boolean).forEach(
          t => gl.deleteTexture(t));
      [this.traceProgram, this.blurProgram, this.displayProgram].forEach(p => gl.deleteProgram(p.program));
      gl.deleteFramebuffer(this.fbo);
      gl.deleteVertexArray(this.vao);
      this.world = null;
    }
  }
  globalThis.AtlasRenderer = AtlasRenderer;
})();
