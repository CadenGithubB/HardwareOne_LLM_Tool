// Test-only adapter: exercise the production browser writer and tensor transforms.
const fs = require('fs');
const vm = require('vm');
const path = require('path');
const html = fs.readFileSync(path.join(__dirname, '../../index.html'), 'utf8');
const quiet = {log(){},group(){},groupEnd(){},warn(){},table(){}};
const ctx = vm.createContext({console: quiet, window:{}, TextEncoder, Blob, Uint8Array,
  Int8Array, Float32Array, Uint32Array, ArrayBuffer, DataView});
const format = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)]
  .map(m=>m[1]).find(s=>s.includes('function buildOutputBin('));
vm.runInContext(format,ctx);
const tokenizerScript = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)]
  .map(m=>m[1]).find(s=>s.includes('function parseTokenizerJson('));
vm.runInContext(tokenizerScript,ctx);
const start = html.indexOf('function transposeF32(');
const end = html.indexOf('function summarizeWeight(',start);
vm.runInContext(html.slice(start,end),ctx);
const worker = html.match(/const _WORKER_SRC = `([\s\S]*?)`;/)[1];
const workerCtx = vm.createContext({self:{postMessage(x){workerCtx.result=x;}},Float32Array,Int8Array});
vm.runInContext(worker,workerCtx);
const fixture = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
ctx.fixture = fixture;
ctx.quantize = (data,fp32)=>{
 workerCtx.self.onmessage({data:{type:'quantize',name:'fixture',tensor:data,
   groupSize:fixture.group_size,isNorm:fp32 || !fixture.quant}});
 const r=workerCtx.result;
 return r.mode==='f32'? {mode:'f32',data:r.data}:{mode:'int8',scales:r.scales,quant:r.quant};
};
// Minimal tokenizer fixture is already serialized independently by Python tests.
vm.runInContext(`
function tokenizerSpecialTokenReport(){return {tokenizer_loaded:false};}
const c=fixture.config, s=fixture.weights;
const get=n=>new Float32Array(s[n]);
const f=n=>quantize(get(n),true);
const layers=[];
for(let i=0;i<c.n_layers;i++){
 const p='transformer.h.'+i+'.';
 const qkv=splitGPT2QKV(get(p+'attn.c_attn.weight'),c.dim);
 layers.push({attn_norm:f(p+'ln_1.weight'),attn_norm_bias:f(p+'ln_1.bias'),
 q:quantize(qkv.q),k:quantize(qkv.k),v:quantize(qkv.v),
 o:quantize(transposeF32(get(p+'attn.c_proj.weight'),c.dim,c.dim)),
 ffn_norm:f(p+'ln_2.weight'),ffn_norm_bias:f(p+'ln_2.bias'),
 gate:{mode:'f32',data:new Float32Array([0])},
 up:quantize(transposeF32(get(p+'mlp.c_fc.weight'),c.dim,c.hidden_dim)),
 down:quantize(transposeF32(get(p+'mlp.c_proj.weight'),c.hidden_dim,c.dim))});
}
result=buildOutputBin({config:c,tokBuf:fixture.tokenizer_json
 ? encodeTokenizerBinary(parseTokenizerJson(fixture.tokenizer_json)) : new Uint8Array(fixture.tokenizer).buffer,
 embedData:quantize(get('transformer.wte.weight')),posEmbedData:f('transformer.wpe.weight'),
 layers,finalNorm:get('transformer.ln_f.weight'),finalNormBias:get('transformer.ln_f.bias'),
 lmHead:fixture.tied?{tied:true}:quantize(get('lm_head.weight')),
 quantType:fixture.quant,groupSize:fixture.group_size});
`,ctx);
ctx.result.blob.arrayBuffer().then(b=>fs.writeFileSync(process.argv[3],Buffer.from(b)));
