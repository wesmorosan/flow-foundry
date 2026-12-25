/* One-frame resampled importance sampling of oriented emitter clusters.
   No temporal or spatial reservoir reuse. Each cluster carries the total
   area of its source faces and references one actual exposed voxel face. */
(() => {
  "use strict";
  const declarations = `
    uniform highp sampler2D uPatchTex;
    uniform int uPatchCount;
    vec3 patchIrradiance(vec3 p, vec3 n, vec3 start, uint pixelSeed, int frame) {
      // Return outgoing diffuse radiance for a white Lambertian receiver.
      if (uPatchCount == 0) return vec3(0);
      float weightSum=0.;
      vec3 chosenResponse=vec3(0), chosenDestination=vec3(0);
      const int proposals=6;
      uint stream=hashBits(pixelSeed ^ hashBits(uint(frame)+340573u));
      for (int k=0; k<proposals; ++k) {
        uint key=stream + uint(k)*9777u;
        // Six stratified uniform draws, transformed by the power alias table.
        float sampleSlot=(float(k)+rand(key+1u))*float(uPatchCount)/float(proposals);
        int slot=min(int(sampleSlot),uPatchCount-1);
        vec4 sampling=texelFetch(uPatchTex,ivec2(1,slot),0);
        int index=fract(sampleSlot)<sampling.z ? slot : int(sampling.w);
        vec4 a=texelFetch(uPatchTex,ivec2(0,index),0);
        vec4 b=texelFetch(uPatchTex,ivec2(1,index),0);
        vec3 le=texelFetch(uPatchTex,ivec2(2,index),0).rgb;
        int code=int(b.x), axis=code/2;
        vec3 nl=vec3(0); nl[axis]=(code%2==0)?-1.:1.;
        // Dither on the real open face. Jitter remains strictly inside it.
        vec3 dest=a.xyz;
        dest[(axis+1)%3]+=(rand(key+3u)-.5)*.995;
        dest[(axis+2)%3]+=(rand(key+5u)-.5)*.995;
        vec3 delta=dest-p;
        float d2=dot(delta,delta);
        vec3 wi=delta*inversesqrt(max(d2,1e-8));
        float cosR=max(0.,dot(n,wi)), cosE=max(0.,-dot(nl,wi));
        // Finite-disc near-field approximation bounds the lumped-area form factor.
        vec3 response=le*(a.w*cosR*cosE/(3.14159265*d2+a.w));
        float target=dot(response,vec3(.2126,.7152,.0722));
        if (target<=0.) continue;
        float weight=target/b.y;
        weightSum+=weight;
        if(rand(key+7u)*weightSum < weight) {
          chosenResponse=response/target;
          // Terminate on the air side so the selected light cannot occlude itself.
          chosenDestination=dest+nl*.005;
        }
      }
      if(weightSum<=0.) return vec3(0);
      vec3 shadow=chosenDestination-start;
      float distanceToLight=length(shadow);
      if(distanceToLight<.008) return vec3(0);
      Hit blocker=trace(start,shadow/distanceToLight,distanceToLight-.002);
      if(blocker.mat!=0) return vec3(0);
      return chosenResponse*(weightSum/float(proposals));
    }`;

  function upload(gl, scene) {
    const lights = scene.lights || {count: 0, records: []};
    const count = lights.count;
    if (!Number.isInteger(count) || count < 0 || count > 512 || lights.records.length !== 12 * count)
      throw Error("Invalid emissive patch table.");
    const texture = gl.createTexture();
    if (!texture) throw Error("Could not allocate the emissive patch table.");
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
        gl.TEXTURE_2D, 0, gl.RGBA32F, 3, Math.max(1, count), 0, gl.RGBA, gl.FLOAT,
        count ? new Float32Array(lights.records) : new Float32Array(12));
    return {
      count,
      bind(gl, program, u, unitStart) {
        gl.activeTexture(gl.TEXTURE0 + unitStart);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.uniform1i(u.uPatchTex, unitStart);
        gl.uniform1i(u.uPatchCount, count);
      },
      dispose(gl) { gl.deleteTexture(texture); }
    };
  }

  globalThis.AtlasPatchLighting = {
    declarations,
    shade: "patchIrradiance(p,n,start,seed,sampleIndex)",
    upload,
    uniforms: ["uPatchCount", "uPatchTex"]
  };
})();
