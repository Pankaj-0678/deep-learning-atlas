import Link from "next/link"
import {projects,lookup} from "@/lib/data"
import {sitePath} from "@/lib/site"
type Props={params:Promise<{id:string}>}
export function generateStaticParams(){return projects.map(p=>({id:p.id}))}
export async function generateMetadata({params}:Props){const id=(await params).id;return {title:projects.find(p=>p.id===id)?.title}}
export default async function ProjectPage({params}:Props){
 const {id}=await params,p=projects.find(p=>p.id===id)!
 return <div className="inner stack"><Link className="label" href="/projects/">← Projects / {p.difficulty}</Link>
 <h1>{p.title}</h1><p className="deck">{p.goal}</p>
 <div className="flex wrap"><a className="btn primary" download href={sitePath('/notebooks/'+id+'.ipynb')}>Download notebook</a><a download className="btn" href={sitePath('/examples/'+id+'-project.py')}>Python source</a></div>
 <p>Review <Link href={'/lessons/'+p.lesson+'/'}>{lookup(p.lesson)?.title}</Link> before starting.</p><h2>Data and tools</h2><p>{p.data}</p>
 <h2>Build it</h2><ol className="stack">{p.steps.map(s=><li key={s}>{s}</li>)}</ol><p>Open the notebook in Jupyter or Colab, or run <code>python {id}-project.py</code> with the dependencies above.</p>
 <h2>Evaluate</h2><p>{p.metric}</p><h2>Debug</h2><p>{p.debug}</p><h2>Extend the experiment</h2><p>{p.challenge}</p></div>
}
