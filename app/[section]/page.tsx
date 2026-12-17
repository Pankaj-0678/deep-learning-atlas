import Link from "next/link"
import {cards,lookup,projects,sequence} from "@/lib/data"
import {parts,ranges,modules,pad} from "@/lib/types"
import {paths,terms,papers} from "@/lib/library"
import {labs} from "@/components/labs/catalog"
import {List,History,Quiz} from "@/components/Learning"
import mastery from "../../content/mastery.json"
import {SearchBox,Continue} from "@/components/Nav"
import {Art} from "@/components/Art"
import syllabus from "../../curriculum.json"
const titles:Record<string,string>={curriculum:"Curriculum",mastery:"Module practice",paths:"Learning paths",labs:"Interactive labs",projects:"Projects",math:"Math reference",architectures:"Architecture guide",glossary:"Glossary",papers:"Research papers",bookmarks:"Bookmarks",progress:"My progress",search:"Search",about:"About the Atlas",references:"References"}
export function generateStaticParams(){return Object.keys(titles).map(section=>({section}))}
type Props={params:Promise<{section:string}>}
export async function generateMetadata({params}:Props){return {title:titles[(await params).section]}}
function related(id:string){const c=lookup(id);return c&&<Link className="nextlink" href={'/lessons/'+id+'/'}>{c.title} →</Link>}
function Body({s}:{s:string}){
 switch(s){
 case 'mastery':return <>
  <p className="deck">Work on paper first. Each question offers two hints, a worked solution and a lesson to revisit. Counts reflect your current answers in this browser. Retrying clears just that module’s practice answers.</p>
  <div className="flex wrap">{mastery.map(m=><a className="btn" key={m.module} href={'#practice-'+m.module}>{pad(m.module)} · {modules[m.module-1]}</a>)}</div>
  {mastery.map(m=><Quiz key={m.module} quiz={m.questions} id={'practice-'+m.module} moduleNumber={m.module}/>)}
 </>
 case 'curriculum':return <><p className="deck">{cards.length} published lessons across an eight-part syllabus. Expand a module’s syllabus to see the full planned scope.</p>
 <div className="flex wrap">{parts.map((t,i)=><a key={t} className="btn" href={'#part-'+i}>{pad(i+1)} {t}</a>)}</div>
 {parts.map((name,i)=><section key={name} id={'part-'+i} className="stack"><hr/><span className="label">Part {pad(i+1)}</span><h2>{name}</h2>
 {modules.map((m,j)=>{
 if(j+1<ranges[i][0]||j+1>ranges[i][1])return null
 const subset=cards.filter(c=>c.module===j+1)
 return <div key={m} className="box"><h3>{pad(j+1)} · {m}</h3>
 <List cards={subset}/>{syllabus[j].assessment&&<Link className="nextlink" href={'/mastery/#practice-'+(j+1)}>Practice this module →</Link>}<details style={{marginTop:16}}><summary>{subset.length?"Full syllabus":"Planned module"}</summary><p>{syllabus[j].topics.join(' · ')}</p></details></div>})}</section>)}</>
 case 'paths':return <><p className="deck">Each route includes prerequisites. Follow it in order or skip lessons you’ve completed.</p>
 {paths.map(([title,description,ids],i)=><section key={title} id={'path-'+i} className="box stack"><h2>{title}</h2><p>{description}</p><details open={i===0}><summary>{sequence(ids).length} lessons</summary><List cards={sequence(ids)}/></details></section>)}</>
 case 'labs':return <div className="grid">{labs.map(l=><Link className="box" key={l.id} href={'/labs/'+l.id+'/'}><span className="label">Lab {pad(l.id)}</span><Art n={l.id%4}/><h3>{l.title}</h3><p>{l.summary}</p></Link>)}</div>
 case 'projects':return <><p className="deck">Build a working model or experiment. Each project includes a Python file and a notebook.</p><div className="grid">{projects.map(p=><Link className="box stack" key={p.id} href={'/projects/'+p.id+'/'}><span className="label">{p.difficulty}</span><h3>{p.title}</h3><p>{p.goal}</p></Link>)}</div></>
 case 'math':return <><p className="deck">Read vectors as columns unless a lesson specifies a batch of rows. Choose a symbol to work through its derivation.</p>
 {[
 ['x ∈ ℝⁿ','A column of n real numbers. Its transpose xᵀ has one row.','vectors'],
 ['aᵀb','Dot product. Pair and add products. [2,3] · [4,1] = 8 + 3 = 11.','vectors'],
 ['a ⊙ b','Element-wise product. The same inputs give [8,3].','vectors'],
 ['abᵀ','Outer product. A column times a row gives all pairs, here [[8,2],[12,3]].','matrices'],
 ['W x + b','With W of shape m × n and x of shape n × 1, add one bias per output to get m × 1.','matrices'],
 ['∂L / ∂w','The change in scalar loss per tiny change of one weight, holding the others fixed.','gradients'],
 ['∇ₓ L = Wᵀ ∇ᵧ L','For y = Wx + b, sum the contributions from all output coordinates that used each input.','backprop'],
 ['E[X]','Average weighted by probability. A fair coin paying 2 or 0 has expectation 1.','probability'],
 ['−log p','Surprise in natural units. A correct-class probability of 0.5 costs about 0.693.','information'],
 ['σ(z)','Logistic sigmoid 1/(1 + exp(−z)). At z = 0 the result is 0.5.','logistic'],
 ['Σₜ Lₜ','Add per-step losses. If three steps cost 1, 2 and 1, total loss is 4.','bptt']
 ].map(([n,d,id])=><div className="box stack" key={n}><h2>{n}</h2><p>{d}</p>{related(id)}</div>)}</>
 case 'architectures':return <>{[["Dense network","Each input can influence every output. Use fixed-size feature vectors. The parameter count grows with both widths.","neural-networks"],["Convolution","Slide one local rule across an image. Shared weights cut cost and impose spatial structure.","convolution"],["RNN","Carry a small state through time. Memory is compact but processing is sequential.","rnn"],["LSTM","Separate a memory cell from exposed state. Learn gates controlling retention and writing.","lstm"],["GRU","Mix a candidate state with the previous state using an update gate.","gru"],["Transformer","Let positions exchange information through attention, then process each row separately. Dense attention compares all pairs.","transformer"],["VAE","Sample a continuous code, then decode it. Regularization makes nearby codes useful but can weaken reconstructions.","vae"],["Diffusion","Learn a time-conditioned denoiser. Reuse it across many noise levels to sample.","diffusion"]].map(([n,d,id])=><div key={n} className="box stack"><h2>{n}</h2><p>{d}</p>{related(id)}</div>)}</>
 case 'glossary':return terms.map(([n,d,id])=><section key={n} className="box stack"><h3>{n}</h3><p>{d}</p>{related(id)}</section>)
 case 'papers':case 'references':return <><p>Dates below refer to the first arXiv version. Open a title to read the original paper.</p>{papers.map(([n,t,a,id,d])=><section key={n} className="box stack"><small>{a}</small><h3><a href={'https://arxiv.org/abs/'+n}>{t} ↗</a></h3>{s==='papers'&&<><p>{d}</p>{related(id)}</>}</section>)}</>
 case 'bookmarks':return <History cards={cards} saved/>
 case 'progress':return <><Continue cards={cards}/><Link className="nextlink" href="/mastery/">Review module practice →</Link><History cards={cards}/></>
 case 'search':return <SearchBox/>
 case 'about':return <><p className="deck">Deep Learning Atlas is an interactive textbook for learning how neural networks make predictions and how gradients change them.</p><h2>How to study</h2><p>Make a prediction on paper before moving a slider. Calculate one step, run the corresponding script and compare your numbers. When a result surprises you, reduce the example to one input and one weight.</p><h2>What’s available</h2><p>The Atlas is in development. The <Link href="/curriculum/">curriculum</Link> separates available lessons from the broader syllabus. Labs use small illustrative inputs. Training results belong only to the stated data and settings.</p><h2>Privacy and access</h2><p>No account is required. Your answers and bookmarks stay in this browser. <Link href="/progress/">Export your progress</Link> before clearing site data. Python runs in a browser worker with a time limit. Only run code you trust. Framework examples require a separate Python environment.</p></>
 }
}
export default async function Section({params}:Props){const s=(await params).section;return <div className={'inner stack '+(['labs','projects'].includes(s)?'wide':'')}><span className="label">Deep Learning Atlas</span><h1>{titles[s]}</h1><Body s={s}/></div>}
