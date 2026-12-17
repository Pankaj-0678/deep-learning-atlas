"use client"
import Link from "next/link"
import {usePathname} from "next/navigation"
import {useState,useEffect,useRef} from "react"
import {Moon,Sun,Menu,X,Search,Bookmark,ChevronDown,ArrowUpRight} from "lucide-react"
import {Logo} from "./Art"
import {useProgress} from "./State"
import type {Card} from "@/lib/types"
import {sitePath} from "@/lib/site"
export function SearchBox({close}:{close?:()=>void}){
 const [query,set]=useState(""),[items,load]=useState<(Card&{body:string})[]>([]),[error,fail]=useState(false)
 useEffect(()=>{fetch(sitePath('/search.json')).then(r=>r.json()).then(load).catch(()=>fail(true))},[])
 const words=query.trim().toLowerCase().split(/\s+/)
 const hits=items.filter(c=>words.every(w=>(c.title+" "+c.summary+" "+c.body).toLowerCase().includes(w))).sort((a,b)=>Number(b.title.toLowerCase().includes(words[0]))-Number(a.title.toLowerCase().includes(words[0]))||a.module-b.module)
 return <div className="searchbox">
 <div className="flex"><Search/><input aria-label="Search lessons" placeholder="Search lessons, equations and code…" type="search" autoFocus={!!close} value={query} onChange={e=>set(e.target.value)} onKeyDown={e=>{if(e.key==="Enter"&&hits.length)document.getElementById("hit0")?.click()}}/>{close&&<button className="icon" aria-label="Close search" onClick={close}><X/></button>}</div>
 <div className="hits">{error?"Could not load the index. Refresh to try again.":!items.length?"Loading…":!hits.length?"No lessons found. Try a broader term.":hits.map((c,i)=><Link id={'hit'+i} key={c.id} onClick={close} href={'/lessons/'+c.id+'/'}><strong>{c.title}</strong><br/>{c.summary}</Link>)}</div></div>
}
const nav=[["Curriculum","curriculum"],["Learning paths","paths"],["Labs","labs"],["Projects","projects"]]
const resources=[["Math reference","math"],["Architecture guide","architectures"],["Glossary","glossary"],["Research papers","papers"],["Sources","references"],["About","about"],["Bookmarks","bookmarks"],["My progress","progress"]]
export function Nav(){
 const {p,update,ready}=useProgress(),[mobile,toggle]=useState(false)
 const path=usePathname()
 const dialog=useRef<HTMLDialogElement>(null),menu=useRef<HTMLDetailsElement>(null)
 function close(){toggle(false);menu.current?.removeAttribute("open");dialog.current?.close()}
 useEffect(()=>{
 function keys(e:KeyboardEvent){if(e.key==="Escape")close()
 if(((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k")||(e.key==="/"&&!/INPUT|TEXTAREA/.test((e.target as HTMLElement).tagName))){e.preventDefault();dialog.current?.showModal()}}
 function outside(e:MouseEvent){if(!menu.current?.contains(e.target as Node))menu.current?.removeAttribute("open")}
 window.addEventListener("keydown",keys);document.addEventListener("click",outside)
 return ()=>{window.removeEventListener("keydown",keys);document.removeEventListener("click",outside)}
 },[])
 const links=(arr:string[][])=>arr.map(([name,url])=><Link key={url} aria-current={path==="/"+url+"/"?"page":undefined} href={'/'+url+'/'} onClick={close}>{name}</Link>)
 return <header><div className="navinner flex">
 <Link className="brand flex" href="/" onClick={close}><Logo/>Deep Learning Atlas</Link>
 <nav className="desktop flex">{links(nav)}
 <details ref={menu}><summary>Resources <ChevronDown size={14}/></summary><div>{links(resources)}</div></details></nav>
 <div className="tools flex">
 <button className="searchkey flex" aria-label="Open search" onClick={()=>dialog.current?.showModal()}><Search size={17}/><span>Search</span><kbd>Ctrl K</kbd></button>
 <Link className="icon desktop" href="/bookmarks/" aria-label="Bookmarks"><Bookmark/></Link>
 <button className="icon" disabled={!ready} aria-label={p.dark?"Light theme":"Dark theme"} onClick={()=>update({dark:!p.dark})}>{p.dark?<Sun/>:<Moon/>}</button>
 <button className="icon mobile" aria-expanded={mobile} aria-label="Navigation" onClick={()=>toggle(!mobile)}>{mobile?<X/>:<Menu/>}</button>
 </div>
 {mobile&&<nav className="drawer">{links([...nav,...resources])}</nav>}
 <dialog ref={dialog} aria-label="Search Atlas" onClick={e=>{if(e.target===dialog.current)close()}}><SearchBox close={close}/></dialog>
 </div></header>
}
export function Continue({cards}:{cards:Card[]}){
 const {p}=useProgress()
 const c=cards.find(c=>c.id===p.last)
 if(!c)return null
 return <Link className="continue flex" href={'/lessons/'+c.id+'/'}>Continue learning · {c.title}<ArrowUpRight/></Link>
}
