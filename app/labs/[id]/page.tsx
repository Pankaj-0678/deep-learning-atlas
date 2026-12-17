import Link from "next/link"
import {labs} from "@/components/labs/catalog"
import Lab from "@/components/labs"
import {cards} from "@/lib/data"
import {pad} from "@/lib/types"
import {List} from "@/components/Learning"
type Props={params:Promise<{id:string}>}
export function generateStaticParams(){return labs.map(l=>({id:String(l.id)}))}
export async function generateMetadata({params}:Props){const id=Number((await params).id);return {title:labs.find(l=>l.id===id)?.title}}
export default async function Page({params}:Props){
 const id=Number((await params).id),l=labs.find(l=>l.id===id)!,related=cards.filter(c=>c.labs.includes(id))
 return <div className="inner stack"><Link href="/labs/" className="label">← Labs / {pad(l.id)}</Link><h1>{l.title}</h1><p className="deck">{l.summary}</p>
 <Lab id={id}/>{related.length>0&&<><h2>Related lessons</h2><List cards={related}/></>}</div>
}
