"use client"
import {createContext,useContext,useEffect,useState,useCallback,type ReactNode} from "react"
export type Progress={done:string[];saved:string[];last:string;answers:Record<string,number>;dark:boolean;large:boolean;motion:boolean}
const empty:Progress={done:[],saved:[],last:"",answers:{},dark:false,large:false,motion:true}
function validate(obj:Progress){
 if(!obj||["dark","large","motion"].some(k=>typeof obj[k as keyof Progress]!=="boolean")||typeof obj.last!=="string"||![obj.done,obj.saved].every(a=>Array.isArray(a)&&a.every(s=>typeof s==="string"))||!obj.answers||typeof obj.answers!=="object"||Array.isArray(obj.answers)||!Object.values(obj.answers).every(n=>Number.isInteger(n)&&n>=0))throw Error("Invalid progress file")
 return obj
}
const Context=createContext({p:empty,update:(patch:Partial<Progress>)=>{void patch},ready:false})
export const useProgress=()=>useContext(Context)
export function Provider({children}:{children:ReactNode}){
 const [p,set]=useState(empty),[ready,init]=useState(false),[error,report]=useState(false)
 const update=useCallback((patch:Partial<Progress>)=>set(old=>({...old,...patch})),[])
 useEffect(()=>{
 const timer=setTimeout(()=>{
 try{const raw=localStorage.getItem("atlas-v1");if(raw)set(validate(JSON.parse(raw)))}catch{report(true)}
 init(true)
 },0)
 return ()=>clearTimeout(timer)
 },[])
 useEffect(()=>{
 if(!ready)return
 const root=document.documentElement
 root.classList.toggle("dark",p.dark)
 root.classList.toggle("large",p.large)
 root.classList.toggle("still",!p.motion)
 try{localStorage.setItem("atlas-v1",JSON.stringify(p))}catch{queueMicrotask(()=>report(true))}
 },[p,ready])
 return <Context.Provider value={{p,update,ready}}>{error&&<p role="alert">Local storage is unavailable or unreadable. Export a backup from Progress.</p>}{children}</Context.Provider>
}
export function Preferences(){
 const {p,update}=useProgress()
 const [message,say]=useState("")
 return <div className="box stack"><h2>Reading preferences</h2>
 {(["dark","large","motion"] as const).map((k,i)=><label key={k}><input type="checkbox" checked={p[k]} onChange={()=>update({[k]:!p[k]})}/> {["Dark theme","Larger lesson text","Allow motion"][i]}</label>)}
 <p>Progress lives in this browser. Importing a backup replaces your current progress and preferences.</p>
 <div className="flex wrap"><a className="btn" download="atlas-progress.json" href={"data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify(p))}>Export progress</a>
 <label className="btn file">Import progress<input aria-label="Import progress" type="file" accept=".json" onChange={async e=>{const file=e.target.files?.[0];e.target.value="";if(!file)return
 try{const data=validate(JSON.parse(await file.text()));if(confirm("Replace your progress with this backup?")){update(data);say("Backup restored.")}}catch{say("Invalid progress file. Your data is unchanged.")}}}/></label>
 <button className="btn" onClick={()=>{if(confirm("Erase all lesson progress, quiz answers and bookmarks?")){update({...empty,dark:p.dark,large:p.large,motion:p.motion});say("Learning data cleared.")}}}>Reset progress</button></div><span role="status">{message}</span></div>
}
