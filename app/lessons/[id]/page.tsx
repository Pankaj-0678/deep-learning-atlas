import Link from "next/link"
import {cards,lesson,lookup,projects} from "@/lib/data"
import {modules,pad} from "@/lib/types"
import {Reading,Quiz,Complete} from "@/components/Learning"
import {Code} from "@/components/Code"
import {labs} from "@/components/labs/catalog"
import mastery from "../../../content/mastery.json"
type Props={params:Promise<{id:string}>}
export function generateStaticParams(){return cards.map(({id})=>({id}))}
export async function generateMetadata({params}:Props){return {title:lookup((await params).id)?.title}}
export default async function Page({params}:Props){
 const {id}=await params,c=lesson(id),i=cards.findIndex(k=>k.id===id),prev=cards[i-1],next=cards[i+1]
 return <Reading id={id} cards={cards}>
 <article>
 <div className="label">Module {pad(c.module)} · {modules[c.module-1]}</div>
 <h1>{c.title}</h1><p className="deck">{c.summary}</p>
 <small>{c.difficulty} · {c.minutes} min estimated</small>
 <div className="goals"><b>What you’ll learn</b><ul>{c.objectives.map(o=><li key={o}>{o}</li>)}</ul>
 {c.prerequisites.length>0&&<>Review first {c.prerequisites.map(p=><Link key={p} href={'/lessons/'+p+'/'}>{lookup(p)?.title} </Link>)}</>}</div>
 <div className="prose" dangerouslySetInnerHTML={{__html:c.html}}/>
 {c.labs.map(n=><Link key={n} className="continue flex" href={'/labs/'+n+'/'}>Open lab · {labs.find(l=>l.id===n)?.title} →</Link>)}
 {!!c.code.length&&<Code variants={c.code}/>}
 {projects.filter(p=>p.lesson===id).map(p=><Link className="continue" href={'/projects/'+p.id+'/'} key={p.id}>Project · {p.title} →</Link>)}
 <Quiz quiz={c.quiz} id={id}/><Complete id={id}/>
 {mastery.some(m=>m.module===c.module)&&<Link className="nextlink" href={'/mastery/#practice-'+c.module}>Practice the whole module →</Link>}
 <div className="pager flex">{prev&&<Link href={'/lessons/'+prev.id+'/'}>← {prev.title}</Link>}{next&&<Link href={'/lessons/'+next.id+'/'}>{next.title} →</Link>}</div>
 </article><aside className="toc"><span className="label">On this page</span>
 {c.outline.map((h,i)=><a key={i} href={'#section-'+(i+1)}>{h}</a>)}
 {!!c.code.length&&<a href="#code">Try the code</a>}<a href="#check">Knowledge check</a>
 <hr/><Link href="/math/">Math reference</Link><Link href="/glossary/">Glossary</Link></aside>
 </Reading>
}
