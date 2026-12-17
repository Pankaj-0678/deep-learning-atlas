import Link from "next/link"
import {ArrowRight,ArrowUpRight,BookOpen,FlaskConical,Route,FolderCode} from "lucide-react"
import {Art} from "@/components/Art"
import {Continue} from "@/components/Nav"
import Landscape from "@/components/Landscape"
import {cards,projects} from "@/lib/data"
import {ranges,parts,pad} from "@/lib/types"
import {labs} from "@/components/labs/catalog"
function Section({title,url,label,children}:{title:string;url:string;label:string;children:React.ReactNode}){
 return <section className="homeSection"><div className="sectionHead flex"><h2>{title}</h2><Link href={url} className="nextlink">{label} <ArrowRight/></Link></div>{children}</section>
}
export default function Home(){return <>
<div className="hero"><div className="container">
<div className="pitch">
<div className="eyebrow"><i/> Interactive textbook</div>
<h1>Deep Learning<br/><em>Atlas</em></h1>
<p>Learn deep learning from first principles with visual explanations, step-by-step math, and code you can run.</p>
<div className="flex actions"><Link className="btn primary" href="/lessons/intro/">Start learning <ArrowRight/></Link><Link href="/curriculum/" className="btn"><BookOpen/>Explore curriculum</Link></div>
</div><Landscape/>
</div></div>
<div className="container">
<Continue cards={cards}/>
<Section title="Learning roadmap" label="View full curriculum" url="/curriculum/">
<div className="grid four">{parts.slice(0,4).map((name,i)=>{
const [a,b]=ranges[i];const count=cards.filter(c=>c.module>=a&&c.module<=b).length
return <Link className={'part tone'+i} key={name} href={'/curriculum/#part-'+i}>
<div className="flex"><span>Part {pad(i+1)}</span><ArrowUpRight/></div>
<Art n={i}/><h3>{name}</h3><small>{b-a+1} {a===b?'module':'modules'} · {count?count+(count===1?' lesson':' lessons'):'Planned'}</small></Link>})}</div>
</Section>
<Section title="Interactive labs" label="All labs" url="/labs/"><div className="grid">{[5,10,14].map(id=>labs.find(l=>l.id===id)).map(l=>l&&<Link key={l.id} className="box" href={'/labs/'+l.id+'/'}><FlaskConical/><h3>{l.title}</h3><p>{l.summary}</p></Link>)}</div></Section>
<Section title="Learning paths" label="All paths" url="/paths/"><div className="grid">{['Complete beginner','Mathematics first','Implementation first'].map((n,i)=><Link key={n} className="box" href={'/paths/#path-'+i}><Route/><h3>{n}</h3></Link>)}</div></Section>
<Section title="Hands-on projects" label="All projects" url="/projects/"><div className="grid">{projects.slice(0,3).map(p=><Link key={p.id} className="box" href={'/projects/'+p.id+'/'}><FolderCode/><h3>{p.title}</h3><p>{p.goal}</p></Link>)}</div></Section>
</div></>}
