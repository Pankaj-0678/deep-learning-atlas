import fs from "node:fs"
import type {Card,Lesson,Project} from "./types"
function read(name:string){return JSON.parse(fs.readFileSync(process.cwd()+"/generated/"+name+".json","utf8"))}
export const cards:Card[]=read("index")
export const projects:Project[]=read("projects")
export const lesson=(id:string):Lesson=>read(id)
export const lookup=(slug:string)=>cards.find(c=>c.id===slug)
export function sequence(ids:string[]){
 const result:Card[]=[]
 function add(id:string){
 const c=lookup(id)
 if(!c||result.includes(c)) return
 c.prerequisites.forEach(add)
 result.push(c)
 }
 ids.forEach(add)
 return result
}
