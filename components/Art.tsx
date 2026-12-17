export function Logo(){return <svg width="35" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true">{[13,7,1].map((y,i)=><path key={i} d={'M2 '+(y+9)+' 18 '+y+'l16 9-16 9Z'} fill={["#30249f","#6758f3","#998bff"][i]} stroke="var(--panel)" strokeWidth="1.35"/>)}</svg>}

export function Art({n}:{n:number}){
const ns=[3,4,3]
return <svg className={'art tone'+n%4} viewBox="0 0 136 96" aria-hidden="true" stroke="currentColor" fill="none" strokeWidth="1.4" strokeLinejoin="round" strokeLinecap="round">
{n%4===0? <g transform="translate(14 3)">
{Array.from({length:7},(_,i)=><g opacity=".45" strokeWidth=".8" key={i}><path d={'M'+(12+9*i)+' '+(62+4*i)+'l44 -24M'+(12+7.33*i)+' '+(62-4*i)+'l54 24'}/></g>)}
<path d="M58 63V6l-3 5m3-5 3 5M58 63l54 20 -4-5m4 5 -7 1M58 63 6 84l7 1m-7-1 3-5"/>
<path d="M58 63 94 27 44 12 12 44Z" fill="currentColor" opacity=".13"/>
<path d="M58 63 94 27m-6 1 6-1 -1 6M58 63 12 44l4 5m-4-5 7-1" strokeWidth="2.3"/>
<path d="M12 44 44 12 94 27M44 12v41" strokeDasharray="3 3"/>
</g>:n%4===1?<g>{ns.slice(0,2).map((m,i)=>Array.from({length:m},(_,j)=>Array.from({length:ns[i+1]},(_,k)=><line key={j+'-'+k} x1={22+i*46} x2={68+i*46} y1={48+(j-(m-1)/2)*24} y2={48+(k-(ns[i+1]-1)/2)*24} opacity=".6"/>)))}
{ns.map((m,i)=>Array.from({length:m},(_,j)=><circle key={j} cx={22+46*i} cy={48+(j-(m-1)/2)*24} r="6.4" fill="var(--tint)" strokeWidth="2"/>))}
</g>:n%4===2?<g>{[0,1,2].map(i=><g key={i} transform={'translate('+(16+27*i)+' '+(26-7*i)+') skewY(18)'}><rect width="50" height="51" fill="var(--tint)"/>{Array.from({length:4},(_,j)=><path key={j} d={'M0 '+(10+j*10)+'h50M'+(10+j*10)+' 0v51'} opacity=".68"/>)}<rect x={i*10} y="10" width="20" height="20" fill="currentColor" opacity=".4"/></g>)}</g>:<g>{Array.from({length:13},(_,i)=><path key={i} d={'M6 '+(47+i*2)+' C42 '+(-59+i*12)+' 80 '+(161-i*13)+' 130 '+(45-i*1.2)} opacity={.5+i*.04}/>)}</g>}
</svg>}
