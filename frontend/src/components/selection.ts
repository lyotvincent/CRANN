export type SelectionOperation = 'replace' | 'add' | 'remove' | 'intersect'
export function combineSelection(current:number[],incoming:number[],operation:SelectionOperation):number[]{
  const next=new Set(incoming),old=new Set(current)
  if(operation==='replace')return [...next].sort((a,b)=>a-b)
  if(operation==='add')return [...new Set([...old,...next])].sort((a,b)=>a-b)
  return [...old].filter(id=>operation==='remove'?!next.has(id):next.has(id)).sort((a,b)=>a-b)
}
export function inPolygon(x:number,y:number,xs:number[],ys:number[]):boolean {
  if(xs.length<3||xs.length!==ys.length)return false
  let inside=false
  for(let i=0,j=xs.length-1;i<xs.length;j=i++){
    const dx=xs[i]-xs[j],dy=ys[i]-ys[j],cross=(x-xs[j])*dy-(y-ys[j])*dx
    if(Math.abs(cross)<1e-9&&x>=Math.min(xs[i],xs[j])&&x<=Math.max(xs[i],xs[j])&&y>=Math.min(ys[i],ys[j])&&y<=Math.max(ys[i],ys[j]))return true
    if((ys[i]>y)!==(ys[j]>y)&&x<(xs[j]-xs[i])*(y-ys[i])/(ys[j]-ys[i])+xs[i])inside=!inside
  }
  return inside
}
