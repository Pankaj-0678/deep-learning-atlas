"use client"
import Link from "next/link"
import {useEffect,useState} from "react"
import {Bookmark,Check,Printer,PanelLeft,ArrowRight,Type,CircleCheck} from "lucide-react"
import {useProgress,Preferences} from "./State"
import type {Card,Question} from "@/lib/types"
import {modules,pad} from "@/lib/types"
function flip(arr:string[],id:string){return arr.includes(id)?arr.filter(s=>s!==id):[...arr,id]}
export function Reading({id,children,cards}:{id:string;children:React.ReactNode;cards:Card[]}){
 const {p,update,ready}=useProgress()
 const [open,toggle]=useState(true),[mobile,show]=useState(false),[scroll,move]=useState(0)
 useEffect(()=>{if(ready)update({last:id})},[id,ready,update])
 useEffect(()=>{
 function measure(){move(Math.min(100,100*window.scrollY/Math.max(1,document.documentElement.scrollHeight-window.innerHeight)))}
 measure();window.addEventListener("scroll",measure,{passive:true})
 const buttons=Array.from(document.querySelectorAll(".prose .katex-display")).map(node=>{
 const b=document.createElement("button");b.className="eq";b.textContent="Copy TeX"
 b.onclick=async()=>{await navigator.clipboard.writeText(node.querySelector("annotation")?.textContent??"");b.textContent="Copied";setTimeout(()=>b.textContent="Copy TeX",1600)}
 node.after(b);return b})
 return ()=>{window.removeEventListener("scroll",measure);buttons.forEach(b=>b.remove())}
 },[id])
 return <div className={"reader"+(open?"":" collapsed")+(mobile?" expanded":"")}>
 <div className="readingbar" style={{width:scroll+"%"}}/>
 <div className="readTools flex"><button className="icon" aria-label="Toggle curriculum" onClick={()=>matchMedia("(max-width: 900px)").matches?show(!mobile):toggle(!open)}><PanelLeft/></button>
 <Link href="/curriculum/">Curriculum</Link><span style={{marginRight:"auto"}}> / {pad(cards.find(c=>c.id===id)!.module)}</span>
 <button className="icon" aria-label="Larger text" aria-pressed={p.large} onClick={()=>update({large:!p.large})}><Type/></button>
 <button className="icon" aria-label="Print lesson" onClick={()=>window.print()}><Printer/></button>
 <button aria-label="Bookmark lesson" className="icon" aria-pressed={p.saved.includes(id)} onClick={()=>update({saved:flip(p.saved,id)})}><Bookmark fill={p.saved.includes(id)?"currentColor":"none"}/></button></div>
 <aside className="side"><span className="label">Curriculum</span>{cards.map((c,i)=><div key={c.id}>{cards[i-1]?.module!==c.module&&<b>{pad(c.module)} · {modules[c.module-1]}</b>}<Link href={'/lessons/'+c.id+'/'} aria-current={id===c.id?'page':undefined}>{p.done.includes(c.id)&&<Check size={15}/>} {c.title}</Link></div>)}</aside>
 {children}</div>
}
type PracticeQuestion=Question&{id?:string;nextHint?:string;revision?:string}
export function Quiz({quiz,id,moduleNumber}:{quiz:PracticeQuestion[];id:string;moduleNumber?:number}){
 const {p,update}=useProgress()
 const keys=quiz.map((q,i)=>id+"-"+(q.id??i))
 const attempted=keys.filter(key=>p.answers[key]!==undefined).length
 const correct=quiz.filter((q,i)=>q.answer===p.answers[keys[i]]).length
 return <section id={moduleNumber?id:"check"}><h2>{moduleNumber?pad(moduleNumber)+" · "+modules[moduleNumber-1]:"Knowledge check"}</h2>
 {moduleNumber&&<p role="status">{attempted} of {quiz.length} attempted · {correct} correct</p>}
 {quiz.map((q,i)=>{
 const key=keys[i],a=p.answers[key]
 return <fieldset key={key} className="box"><legend>{i+1}. {q.question}</legend>
 {q.options.map((o,j)=><label key={j} className={a===j?"picked":""}><input type="radio" name={key} checked={a===j} onChange={()=>update({answers:{...p.answers,[key]:j}})}/> {o}</label>)}
 <details><summary>Hint</summary><p>{q.hint}</p></details>
 {q.nextHint&&<details><summary>Second hint</summary><p>{q.nextHint}</p></details>}
 {a!==undefined&&<div className="feedback" role="status">{a===q.answer?<><b>Correct.</b> {q.explanation}</>:<><b>Try again.</b> {q.hint}</>}</div>}
 {a!==q.answer&&<details><summary>Worked answer</summary>{q.options[q.answer]} · {q.explanation}</details>}
 {q.revision&&<Link className="nextlink" href={"/lessons/"+q.revision+"/"}>Review the derivation →</Link>}
 </fieldset>})}
 {moduleNumber&&<button className="btn" disabled={!attempted} onClick={()=>{
 const answers={...p.answers}
 keys.forEach(k=>delete answers[k])
 update({answers})
 }}>Retry this module</button>}</section>
}
export function Complete({id}:{id:string}){
 const {p,update}=useProgress()
 return <button className="btn primary" aria-pressed={p.done.includes(id)} onClick={()=>update({done:flip(p.done,id)})}><CircleCheck/>{p.done.includes(id)?"Completed · Undo":"Mark complete"}</button>
}
export function List({cards}:{cards:Card[]}){
 const {p}=useProgress()
 return <div>{cards.map(c=><Link key={c.id} className="row flex" href={'/lessons/'+c.id+'/'}><div><b>{p.done.includes(c.id)&&<Check size={17}/>} {c.title}</b><small>{c.summary}</small></div><small>{c.minutes} min</small><ArrowRight size={18}/></Link>)}</div>
}
export function History({cards,saved=false}:{cards:Card[];saved?:boolean}){
 const {p}=useProgress()
 const subset=cards.filter(c=>(saved?p.saved:p.done).includes(c.id))
 return <div className="stack">{!saved&&<><h2>{subset.length} of {cards.length} lessons completed</h2><progress value={subset.length} max={cards.length} aria-label="Course progress"/><p>{Object.keys(p.answers).length} questions attempted</p></>}
 {!subset.length?<p>{saved?"Bookmark a lesson using the ribbon beside its print button.":"Mark a lesson complete to see it here."} <Link className="nextlink" href="/curriculum/">Browse lessons →</Link></p>:<List cards={subset}/>}
 {!saved&&<Preferences/>}</div>
}
