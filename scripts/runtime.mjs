import fs from 'node:fs'
import {createHash} from 'node:crypto'
const target='public/runtime/'
const version='314.0.8'
fs.mkdirSync(target,{recursive:true})
for(const file of ['pyodide.mjs','pyodide.asm.mjs','pyodide.asm.wasm','pyodide-lock.json','python_stdlib.zip','numpy']){
 const np=file==='numpy'?JSON.parse(fs.readFileSync(target+'pyodide-lock.json','utf8')).packages.numpy:null
 const name=np?.file_name||file
 const path=target+name
 if(!fs.existsSync(path)){
 const response=await fetch('https://cdn.jsdelivr.net/pyodide/v'+version+'/full/'+name)
 if(!response.ok)throw Error('Could not fetch '+name)
 fs.writeFileSync(path,Buffer.from(await response.arrayBuffer()))
 }
 if(np&&createHash('sha256').update(fs.readFileSync(path)).digest('hex')!==np.sha256)throw Error('Incorrect NumPy checksum')
}
