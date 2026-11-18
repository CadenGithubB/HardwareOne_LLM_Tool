/* Conversion-side provenance. JSON sidecar only; never changes model bytes. */
(function(root){
'use strict';
async function build(files,trainingRun,blob){
  if(!root.crypto?.subtle)return {schema_version:1,hashing_available:false,training_run_verified:false,reason:'WebCrypto unavailable'};
  const hash=async f=>Array.from(new Uint8Array(await root.crypto.subtle.digest('SHA-256',await f.arrayBuffer())),b=>b.toString(16).padStart(2,'0')).join('');
  const source={};
  for(const f of files){if(Object.hasOwn(source,f.name))throw Error('Duplicate provenance filename');source[f.name]=await hash(f);}
  const mismatches=trainingRun?Object.keys(source).filter(name=>trainingRun.artifact_sha256?.[name]!==source[name]):[];
  return {schema_version:1,converted_at:new Date().toISOString(),hashing_available:true,
    binary_sha256:await hash(blob),source_files_sha256:source,
    training_run_verified:!!trainingRun && trainingRun.status==='complete' && mismatches.length===0,
    mismatch_files:mismatches,training_run:trainingRun?{
      run_id:trainingRun.run_id,source:trainingRun.source,arguments:trainingRun.arguments,
      raw_dataset:trainingRun.raw_dataset,training_log:trainingRun.training_log,assessments:trainingRun.assessments
    }:null};
}
if(typeof module!=='undefined')module.exports={build};root.HWProvenance={build};
})(globalThis);
