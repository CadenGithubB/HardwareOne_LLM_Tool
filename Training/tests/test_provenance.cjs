const assert=require('assert/strict');
const {build}=require('../../provenance.js');
(async()=>{
 const f={name:'model.safetensors',arrayBuffer:async()=>new TextEncoder().encode('weights').buffer};
 const a=await build([f],null,new Blob(['model']));assert.equal(a.training_run_verified,false);assert.equal(a.binary_sha256.length,64);
 const run={schema_version:1,run_id:'test',status:'complete',artifact_sha256:a.source_files_sha256};
 assert.equal((await build([f],run,new Blob(['model']))).training_run_verified,true);
 assert.equal((await build([f],{...run,artifact_sha256:{}},new Blob(['model']))).training_run_verified,false);
 console.log('Provenance hashes and mismatch handling passed');
})().catch(e=>{console.error(e);process.exit(1);});
