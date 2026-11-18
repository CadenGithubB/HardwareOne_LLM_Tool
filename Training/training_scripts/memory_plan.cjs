#!/usr/bin/env node
// Read-only planner for existing GPT-2 LLM1 v1/v2 files. No model conversion.
const fs=require('fs');
const {plan}=require('../../memory_planner.js');
function inspect(b) {
 let p=0;
 const take=n=>{if(n<0 || p+n>b.length)throw Error('Truncated binary');const r=b.subarray(p,p+n);p+=n;return r;};
 const u32=()=>take(4).readUInt32LE();
 const h=take(64);
 if(h.toString('ascii',0,4)!=='LLM1'||![1,2].includes(h[4])||![0,1].includes(h[5])||h[21]!==1)throw Error('Supported: GPT-2 LLM1 v1/v2 FP32/INT8');
 const c={dim:h.readUInt16LE(8),hidden_dim:h.readUInt16LE(10),n_layers:h[12],n_heads:h[13],n_kv_heads:h[14],vocab_size:h.readUInt32LE(15),seq_len:h.readUInt16LE(19),arch_type:1};
 const info=h.readUInt32LE(24);take(info);
 const tokEnd=p+4+u32(), V=u32(), M=u32();
 if(V!==c.vocab_size)throw Error('Tokenizer/header vocabulary mismatch');
 const strings=[];for(let i=0;i<V;i++)strings.push(take(take(1)[0]));
 const reachable=new Set();for(let i=0;i<M;i++){const a=u32(),b=u32(),m=u32();if(Math.max(a,b,m)>=V)throw Error('Invalid merge');reachable.add(m);}
 if(p!==tokEnd)throw Error('Tokenizer length mismatch');
 const singles=new Set(strings.filter(s=>s.length===1).map(s=>s[0]));
 const tok={vocab_count:V,merge_count:M,string_bytes:strings.reduce((n,s)=>n+s.length+1,0),
 presplit_count:M?strings.filter((s,i)=>s.length>=2&&s.length<=8&&!reachable.has(i)&&[...s].every(b=>singles.has(b))).length:0};
 const group=h.readUInt16LE(6), q=h[5];if(q&&!group)throw Error('Zero INT8 group size');
 function tensor(n,fp=false){if(u32()!==n)throw Error('Tensor geometry mismatch');take(q&&!fp?n+4*Math.ceil(n/group):4*n);}
 const D=c.dim,H=c.hidden_dim,L=c.n_layers,S=c.seq_len;
 if(!D||!H||!L||!S||!c.n_heads||D%c.n_heads||c.n_kv_heads!==c.n_heads)throw Error('Invalid GPT-2 geometry');
 tensor(V*D);tensor(S*D,true);
 for(let i=0;i<L;i++){tensor(D,true);if(h[4]>=2)tensor(D,true);for(let j=0;j<4;j++)tensor(D*D);tensor(D,true);if(h[4]>=2)tensor(D,true);tensor(1,true);tensor(D*H);tensor(H*D);}
 tensor(D,true);if(h[4]>=2)tensor(D,true);const tied=take(1)[0];if(tied>1)throw Error('Invalid tied flag');if(!tied)tensor(V*D);
 if(p!==b.length)throw Error('Trailing data');
 return {config:c,tokenizer:tok,options:{version:h[4],quant:q?'int8':'fp32',group_size:group,tied:!!tied,metadata_bytes:info+16*1024}};
}
module.exports={inspect};
if(require.main===module){
 try{
 const args=process.argv.slice(2),opts={};
 if(args.includes('--help')){console.log('node memory_plan.cjs --binary model.bin [--device s3|p4] [--context N] [--kv fp16|fp32|int8] [--free-mib N --largest-mib N] [--internal-kib N --largest-internal-kib N] [--reserve-mib N] [--overhead-kib N] [--output report.json]');process.exit(0);}
 const allowed=new Set(['binary','device','context','kv','free-mib','largest-mib','internal-kib','largest-internal-kib','reserve-mib','overhead-kib','output']);
 for(let i=0;i<args.length;i+=2){const k=args[i].replace(/^--/,'');if(!allowed.has(k)||args[i+1]===undefined)throw Error('Unknown/incomplete option '+args[i]);opts[k]=args[i+1];}
 if(!opts.binary)throw Error('--binary required');
 const data=inspect(fs.readFileSync(opts.binary));const o=data.options;
 o.device=opts.device??'s3';if(!['s3','p4'].includes(o.device))throw Error('device must be s3 or p4');
 for(const [key,out,mul] of [['context','context',1],['free-mib','free_psram_bytes',1048576],['largest-mib','largest_psram_bytes',1048576],['internal-kib','free_internal_bytes',1024],['largest-internal-kib','largest_internal_bytes',1024],['reserve-mib','reserve_bytes',1048576],['overhead-kib','overhead_bytes',1024]]) if(opts[key]!==undefined)o[out]=Math.round(Number(opts[key])*mul);
 if(opts.kv)o.kv_precision=opts.kv;
 const result=JSON.stringify(plan(data.config,data.tokenizer,o),null,2)+'\n';
 if(opts.output){if(require('path').resolve(opts.output)===require('path').resolve(opts.binary))throw Error('Output cannot overwrite binary');fs.writeFileSync(opts.output,result);}else process.stdout.write(result);
 }catch(e){console.error(e.message);process.exitCode=2;}
}
