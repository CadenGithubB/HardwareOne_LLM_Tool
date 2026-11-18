/* Shared browser/Node memory planner. Geometry mirrors HardwareOne 138c59fb
 * computeMemoryLayout and llmKvCacheBytes. Budgets are pre-load measurements.
 * Results are estimates, never a guarantee that fragmented heaps can allocate.
 */
(function(root) {
'use strict';
const MiB = 1048576;
function integer(v, name, min=1) {
  if (!Number.isSafeInteger(v) || v < min) throw Error(name+' must be an integer >= '+min);
  return v;
}
function tokenizerMemory(tok) {
  const enc = new TextEncoder();
  const strings = tok.vocab.map(s=>enc.encode(s.replace(/Ġ/g,' ').replace(/Ċ/g,'\n').replace(/ĉ/g,'\t')));
  const singles = new Set(strings.filter(s=>s.length===1).map(s=>s[0]));
  const reachable = new Set(tok.merges.map(m=>m.mergedId));
  const presplit = tok.merges.length ? strings.filter((s,i)=>s.length>=2 && s.length<=8 && !reachable.has(i) && [...s].every(b=>singles.has(b))).length : 0;
  return {vocab_count:strings.length, merge_count:tok.merges.length,
    string_bytes:strings.reduce((n,s)=>n+s.length+1,0), presplit_count:presplit};
}
function plan(c, tok, o={}) {
  const D=integer(c.dim,'dim'), H=integer(c.hidden_dim,'hidden_dim'), L=integer(c.n_layers,'layers');
  const V=integer(c.vocab_size,'vocab'), N=integer(c.n_heads,'heads'), K=integer(c.n_kv_heads,'kv heads');
  const S=integer(c.seq_len,'trained context'), C=integer(o.context??S,'context');
  if (D%N || N%K || C>S) throw Error('Invalid heads or requested context exceeds trained context');
  if (![0,1].includes(c.arch_type) || ![1,2].includes(o.version??2)) throw Error('Unsupported architecture/version');
  const gpt=c.arch_type===1, beta=gpt && (o.version??2)>=2, kv=D*K/N, head=D/N;
  const quant=o.quant??'int8', group=integer(o.group_size??128,'group size');
  if (!['int8','fp32'].includes(quant)) throw Error('Only existing FP32/INT8 weight formats can be budgeted');
  const precision=o.kv_precision??'fp16';
  if (!['fp32','fp16','int8'].includes(precision)) throw Error('Unknown KV precision');
  const shapes=[V*D];
  for(let i=0;i<L;i++) shapes.push(D*D,D*kv,D*kv,D*D,...(gpt?[]:[H*D]),D*H,H*D);
  if(o.tied===false) shapes.push(V*D);
  const matrix=shapes.reduce((a,b)=>a+b,0);
  const norms=2*L*D+D+(gpt?S*D+L:0)+(beta?2*L*D+D:0);
  const scales=quant==='int8'?4*shapes.reduce((a,n)=>a+Math.ceil(n/group),0):0;
  const weightsFp=4*norms+(quant==='fp32'?4*matrix:scales), weightsQ=quant==='int8'?matrix:0;
  const hot=4*(5*D+2*H+head+(precision==='fp32'?0:2*kv+head));
  const t=tok??{vocab_count:V,merge_count:V,string_bytes:V*16,presplit_count:V};
  for(const k of ['vocab_count','merge_count','string_bytes','presplit_count']) integer(t[k],k,0);
  const tokenBlocks=[4*t.vocab_count,t.string_bytes,12*t.merge_count,
    t.merge_count?12*Math.max(16,2*t.merge_count):0,12*t.presplit_count];
  const tokenizer=tokenBlocks.reduce((a,b)=>a+b,0);
  const reserve=o.reserve_bytes??400*1024, overhead=o.overhead_bytes??64*1024, metadata=o.metadata_bytes??16*1024;
  [reserve,overhead,metadata].forEach(v=>integer(v,'reserve/overhead/metadata',0));
  const free=o.free_psram_bytes??null, largest=o.largest_psram_bytes??null;
  const internal=o.free_internal_bytes??null, largestInternal=o.largest_internal_bytes??null;
  for(const v of [free,largest,internal,largestInternal]) if(v!==null) integer(v,'measured free memory',0);
  if(free!==null && largest!==null && largest>free) throw Error('Largest PSRAM block exceeds total free PSRAM');
  if(internal!==null && largestInternal!==null && largestInternal>internal) throw Error('Largest internal block exceeds total free internal RAM');
  const hotInInternal=internal!==null && largestInternal!==null && internal>=hot+1024 && largestInternal>=hot;
  function at(context) {
    const count=2*L*context*kv;
    const cache=precision==='int8'?Math.ceil(count/4)*4+8*L*context*K:count*(precision==='fp16'?2:4);
    const cold=cache+4*(N*context+V);
    const scratch=4*V+4*context+4*(context+2); // sample indices, generation history, prompt IDs
    const blocks=[weightsFp,weightsQ,cold,...tokenBlocks,4*V,4*context,4*(context+2),...(hotInInternal?[]:[hot])];
    const subtotal=weightsFp+weightsQ+tokenizer+cold+scratch+(hotInInternal?0:hot)+metadata+overhead;
    return {context,kv_cache_bytes:cache,cold_contiguous_bytes:cold,auxiliary_bytes:scratch,
      psram_needed_bytes:subtotal+reserve,psram_model_and_runtime_bytes:subtotal,
      largest_allocation_bytes:Math.max(...blocks), total_budget_ok:free===null?null:subtotal+reserve<=free,
      individual_blocks_ok:largest===null?null:Math.max(...blocks)<=largest};
  }
  const requested=at(C);
  let maxContext=null;
  if(free!==null && largest!==null) {
    maxContext=0;
    for(let n=1;n<=S;n++) {const a=at(n);if(a.total_budget_ok && a.individual_blocks_ok) maxContext=n;}
  }
  const failed=requested.total_budget_ok===false || requested.individual_blocks_ok===false;
  return {schema_version:1,device:o.device??'custom',nominal_psram_bytes:o.device==='p4'?32*MiB:o.device==='s3'?8*MiB:null,
    status:failed?'does_not_fit':free===null || largest===null?'needs_measurements':'within_estimated_budgets',
    weights_fp32_and_scales_bytes:weightsFp,weights_int8_bytes:weightsQ,tokenizer_bytes:tokenizer,
    tokenizer_is_estimate:!tok,hot_activation_bytes:hot,hot_location:hotInInternal?'internal':'psram_fallback_budgeted',
    internal_auxiliary_reserve_bytes:1024,metadata_allowance_bytes:metadata,allocator_and_transient_allowance_bytes:overhead,
    application_reserve_bytes:reserve,measured_free_psram_bytes:free,measured_largest_psram_bytes:largest,
    max_context_by_budget:maxContext,requested,
    caveats:['Measure free/largest heaps before loading. Existing application allocations are already excluded from free memory.',
      'Largest-block checks are necessary, not sufficient: allocation order and fragmentation can still prevent loading.',
      'Metadata, allocator and transient allowances are configurable estimates. Confirm peak memory and actual context on device.',
      '32 MiB P4 and 8 MiB S3 are nominal profiles, not measured usable capacity.']};
}
const api={plan,tokenizerMemory};
if(typeof module!=='undefined') module.exports=api;
root.HWMemoryPlanner=api;
})(typeof globalThis!=='undefined'?globalThis:this);
