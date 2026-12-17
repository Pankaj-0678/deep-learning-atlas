import fs from 'node:fs'
import matter from 'gray-matter'
import { unified } from 'unified'
import remark from 'remark-parse'
import gfm from 'remark-gfm'
import math from 'remark-math'
import html from 'remark-rehype'
import katex from 'rehype-katex'
import stringify from 'rehype-stringify'
import {codeToHtml} from 'shiki'
import {projects} from './projects.mjs'
import {guideFor} from './guides.mjs'
const read=f=>fs.readFileSync(f,'utf8').replace(/^\uFEFF/,'').replaceAll('\r','')
const save=(f,o)=>fs.writeFileSync(f,JSON.stringify(o,null,2)+'\n')
const basePath=process.env.NEXT_PUBLIC_BASE_PATH||''
if(basePath&&!/^([/][a-zA-Z0-9_-]+)+$/.test(basePath))throw Error("Invalid site base path")
function prefixLessonLinks(){
 return function visit(node){
  if(node.type==='link'&&/^\/(?!\/)/.test(node.url))node.url=basePath+node.url
  node.children?.forEach(visit)
 }
}
const renderer=unified().use(remark).use(gfm).use(math).use(prefixLessonLinks).use(html).use(katex,{strict:"ignore"}).use(stringify)
for(const dir of ['generated','public/examples','public/notebooks'])fs.mkdirSync(dir,{recursive:true})
const experiments={vectors:[1],matrices:[1],derivatives:[2],gradients:[2],curvature:[24],regression:[3],optimization:[3],'neural-networks':[4],backprop:[5],'batched-dense':[23],activations:[6],convolution:[7],embeddings:[8],word2vec:[8],rnn:[9],bptt:[10],lstm:[11],gru:[12],tokens:[13],attention:[14],transformer:[15,16,17,22],language:[18],autoencoder:[19],diffusion:[20,21]}
const cards=[],search=[],records=[]
const byOrder=(a,b)=>a.module-b.module||a.order-b.order
const fail=msg=>{throw Error(msg)}
const available=(await import('../components/labs/catalog.ts')).labs.map(l=>l.id)
const unique=(values,kind)=>{if(new Set(values).size!==values.length)fail('Duplicate '+kind)}
unique(available,'lab ID')
unique(projects.map(p=>p.id),'project ID')
function checkQuestion(q,file){
 const valid=s=>typeof s==='string' && s.trim().length>0
 if(![q.question,q.hint,q.explanation].every(valid)||!Number.isInteger(q.answer)||!Array.isArray(q.options)||q.options.length<2||!q.options.every(valid)||!q.options[q.answer]||new Set(q.options).size!==q.options.length)fail(file+' invalid quiz '+JSON.stringify(q))
}
for(const f of fs.readdirSync('content').filter(f=>f.endsWith('.md'))){
 const id=f.slice(0,-3),{data:d,content}=matter(read('content/'+f))
 if(!/^[a-z0-9-]+$/.test(id)||!d.title||!d.summary||!(d.module>=1&&d.module<=28)||!Number.isFinite(d.order)||!d.objectives?.length||!Array.isArray(d.prerequisites)||!d.quiz?.length)fail(f+' invalid metadata')
 if(!Number.isInteger(d.module)||!Number.isInteger(d.order)||d.order<1||!Array.isArray(d.quiz)||!Array.isArray(d.objectives))fail(f+' invalid chapter')
 for(const q of d.quiz)checkQuestion(q,f)
 const result=await renderer.process(content)
 if(result.messages.length)fail(f+' '+result.messages.join('\n'))
 const outline=[]
 const body=String(result).replace(/<h2>(.*?)<\/h2>/g,(_,heading)=>{outline.push(heading.replace(/<[^>]*>/g,'').replaceAll('&amp;','&'));return '<h2 id="section-'+outline.length+'">'+heading+'</h2>'})
 if(outline.length<2||/<\/h2>\s*(<h2|$)/.test(body)||body.includes('katex-error'))fail('Check headings and math '+f)
 const code=[]
 for(const name of ['pure-python','numpy','pytorch','keras']){
 const file='implementations/'+name+'/'+id+'.py'
 if(!fs.existsSync(file))continue
 const source=read(file).trimEnd(),path='/examples/'+id+'-'+name+'.py'
 fs.writeFileSync('public'+path,source+'\n')
 const highlighted=await codeToHtml(source,{lang:'python',theme:'github-dark'})
 code.push({name,source,path,html:highlighted,guide:guideFor(id+'-'+name,source)})
 }
 const {module,title,summary,prerequisites,order}=d
 const card={id,module,title,summary,prerequisites,order,minutes:Math.max(2,Math.ceil(content.split(/\s+/).length/160)+d.quiz.length+code.length),difficulty:module<8?'Beginner':module<18?'Intermediate':'Advanced',labs:(experiments[id]??[]).filter(x=>available.includes(x))}
 cards.push(card)
 search.push({...card,body:content+' '+d.quiz.map(q=>q.question).join(' ')+' '+code.map(c=>c.source).join(' ')})
 records.push({...card,chapter:module+'.'+order,content:'content/'+f,objectives:d.objectives,implementations:code.map(c=>c.path),exercises:d.quiz.map(q=>q.question),projects:projects.filter(p=>p.lesson===id).map(p=>p.id),status:'Implemented',verification:'Build validation only. See IMPLEMENTATION_STATUS.md for execution evidence.'})
 save('generated/'+id+'.json',{...d,...card,html:body,outline,code})
}
cards.sort(byOrder)
unique(cards.map(c=>c.id),'lesson ID')
unique(records.map(r=>r.chapter),'chapter')
for(const [lesson,ids] of Object.entries(experiments)){
 if(!cards.some(c=>c.id===lesson))fail('Unknown lesson for lab '+lesson)
 for(const id of ids)if(!available.includes(id))fail('Missing lab '+id)
}
for(const variant of ['pure-python','numpy','keras','pytorch']){
 for(const file of fs.readdirSync('implementations/'+variant)){
  if(file.endsWith('.py')&&!cards.some(c=>file===c.id+'.py'))fail('Orphaned implementation '+variant+'/'+file)
 }
}
const check=(id,path=[])=>{
 if(path.includes(id))fail('cycle '+path.join(' > ')+id)
 const lesson=cards.find(c=>c.id===id)
 if(!lesson)fail('Missing '+id+' required by '+path.join(' > '))
 lesson.prerequisites.forEach(p=>check(p,[...path,id]))
}
cards.forEach(c=>check(c.id))
const mastery=JSON.parse(read('content/mastery.json'))
unique(mastery.map(m=>m.module),'assessment module')
for(const {module,questions} of mastery){
 if(!questions.length)fail('Empty assessment '+module)
 unique(questions.map(q=>q.id),'assessment question in module '+module)
 for(const q of questions){
  checkQuestion(q,'mastery '+module)
  if(!q.id||!/^[a-z0-9-]+$/.test(q.id)||!q.nextHint?.trim()||!cards.some(c=>c.id===q.revision&&c.module===module))fail('Invalid mastery question '+q.id)
 }
}
const plan=read('docs/brief.txt').split('6. COMPLETE CURRICULUM')[1].split('7. STANDARD LESSON')[0].split(/^MODULE /m).slice(1).map((chunk,i)=>{
 const [heading,...lines]=chunk.split('\n')
 const topics=lines.filter(x=>/^(-|\d+\.) /.test(x)).map(x=>x.replace(/^(-|\d+\.) /,''))
 const assessment=mastery.find(m=>m.module===i+1)?.questions.map(q=>q.id)
 return {module:i+1,title:heading.split(': ')[1],topics,assessment,scope:'Planned syllabus. See linked lessons for published coverage.',lessons:records.filter(r=>r.module===i+1).sort(byOrder).map(r=>({...r,next:cards.filter(c=>c.prerequisites.includes(r.id)).map(c=>c.id)}))}
})
if(plan.length!==28)fail('Syllabus mismatch')
save('curriculum.json',plan)
save('generated/index.json',cards)
save('public/search.json',search)
save('generated/projects.json',projects)
for(const p of projects){
 check(p.lesson)
 const path='implementations/projects/'+p.id+'.py'
 const source=read(path)
 fs.copyFileSync(path,'public/examples/'+p.id+'-project.py')
 const notebook={nbformat:4,nbformat_minor:5,metadata:{kernelspec:{display_name:'Python 3',language:'python',name:'python3'}},cells:[
 {cell_type:'markdown',id:'brief',metadata:{},source:['# '+p.title,p.goal,p.data,...p.steps].join('\n\n')},
 {cell_type:'code',id:'run',metadata:{},source,execution_count:null,outputs:[]},
 {cell_type:'markdown',id:'review',metadata:{},source:[p.metric,p.debug,p.challenge].join('\n\n')}]}
 save('public/notebooks/'+p.id+'.ipynb',notebook)
}
console.log(cards.length+' lessons, '+projects.length+' projects, '+available.length+' labs')
