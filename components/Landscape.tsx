"use client"
import {useEffect,useState} from "react"
import {Play,Pause,RotateCcw,StepForward} from "lucide-react"

// Squared error bowl, with a wavy ridge along one parameter.
function loss(x:number,y:number){return .32*x*x+.54*y*y+.7*(1-Math.cos(2*x))+.08}
const project=(x:number,y:number,z=loss(x,y))=>[300+69*x-50*y,279+17*x+24*y-39*z].map(k=>+k.toFixed(2))
const values=Array.from({length:43},(_,i)=>-2.35+i*4.7/42)
const path=(points:number[][])=>'M'+points.join('L')
const trail=[[-2.15,-1.85]]
for(let i=0;i<21;i++){
 const [x,y]=trail[i]
 trail.push([x-.17*(.64*x+1.4*Math.sin(2*x)),y-.17*1.08*y])
}
function Surface(){
 return <g>
 {Array.from({length:8},(_,i)=><ellipse key={i} cx="300" cy="341" rx={24+i*25} ry={10+i*9} transform="rotate(-5 300 341)" fill="none" stroke="var(--accent)" strokeWidth=".8" opacity=".19"/>)}
 <g fill="none" stroke="currentColor" opacity=".45" strokeWidth="1">
 <path d="M25 249V77l-4 8m4-8 4 8M25 249l307 153 -6 -8m6 8 -10 1M332 402l237 -115 -10 -1m10 1 -6 8" />
 </g>
 <g fontFamily="Georgia,serif" fontSize="18" fill="currentColor" fontStyle="italic"><text x="7" y="58">Loss</text><text x="161" y="347">w₁</text><text x="474" y="357">w₂</text></g>
 {values.slice(1).map((y,i)=><path key={i} d={path([...values.map(x=>project(x,values[i])),...values.map(x=>project(x,y)).reverse()])+'Z'} fill="url(#wash)" stroke="none" />)}
 {[false,true].map(invert=><g key={String(invert)} stroke="url(#wire)" strokeWidth="1.05" fill="none">{values.map((x,i)=><path key={i} d={path(values.map(y=>invert?project(y,x):project(x,y)))}/>)}</g>)}
 </g>
}
const surface=<Surface/>
export default function Landscape(){
 const [step,set]=useState(7),[playing,play]=useState(false)
 useEffect(()=>{
 if(!playing)return
 const t=setTimeout(()=>{if(step===trail.length-1)play(false);else set(step+1)},430)
 return ()=>clearTimeout(t)
 },[playing,step])
 const points=trail.slice(0,step+1).map(([x,y])=>project(x,y))
 const [x,y]=points[step]
 const last=step===trail.length-1
 return <figure className="landscape">
 <svg viewBox="0 0 600 425" role="img" aria-label="Illustrative loss surface. Orange points trace gradient descent toward a minimum as two weights change.">
 <defs>
 {["wire","wash"].map((name,i)=><linearGradient key={name} id={name} gradientUnits="userSpaceOnUse" x1="35" x2="562" y1="110" y2="210" opacity="1">
 {(i?["#dfdcff","#ebeaff","#dbe5ff","#bcf4ea"]:["#6041cf","#5848e2","#295ed8","#008c96"]).map((c,j)=><stop key={c} offset={j/3} stopColor={c} stopOpacity={i?.68:.86}/>)}</linearGradient>)}
 </defs>
 {surface}
 <path d={path(points)} fill="none" stroke="var(--panel)" strokeWidth="6"/>
 <path d={path(points)} fill="none" stroke="#ed6128" strokeWidth="3" />
 {points.map(([a,b],i)=><circle key={i} cx={a} cy={b} r={i===step?7:4} stroke="white" strokeWidth="1.5" fill="#f25922"/>)}
 <circle cx={x} cy={y} r="13" fill="none" stroke="#ef622d" opacity=".7"/>
 </svg>
 <figcaption className="flex">
 <button className="run" onClick={()=>{if(last)set(0);play(!playing)}}>{playing?<Pause/>:<Play fill="currentColor"/>}{playing?"Pause":last?"Replay":"Run descent"}</button>
 <button className="icon" aria-label="Step forward" disabled={last} onClick={()=>{play(false);set(step+1)}}><StepForward/></button>
 <button className="icon" aria-label="Reset descent" onClick={()=>{play(false);set(0)}}><RotateCcw/></button>
 <output>Loss {loss(trail[step][0],trail[step][1]).toFixed(3)}</output>
 </figcaption>
 </figure>
}
