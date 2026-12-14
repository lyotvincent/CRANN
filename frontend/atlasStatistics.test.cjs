const {test} = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const vm = require('node:vm')
const ts = require('typescript')
const context = {exports:{},require:()=>({__esModule:true,default:fs.readFileSync('src/cellTypeAliases.json','utf8')})}
vm.runInNewContext(ts.transpileModule(fs.readFileSync('src/atlasStatistics.ts','utf8'),{compilerOptions:{module:ts.ModuleKind.CommonJS}}).outputText,context)
const summarize = (...args) => JSON.parse(JSON.stringify(context.exports.summarizeAtlasTypes(...args)))
const meta = (id,n,items) => ({id,n_cells:n,distributions:{cell_type:items.map(([label,count])=>({label,count}))}})
test('pools identical labels and accounts for missing annotations',()=>{
  const stats=summarize([meta('a',10,[['T cell',5],['Rare cell',2],['unknown',1]]),meta('b',5,[['T cell',3],['B cell',2]])],'',15)
  assert.equal(stats.items.reduce((n,item)=>n+item.count,0),15)
  assert.equal(stats.items.find(item=>item.label==='T cell').count,8)
  assert.equal(stats.unnamed,3)
  assert.equal(stats.items.find(item=>item.label==='Rare cell').count,2)
})
test('single-atlas scope excludes all other atlas counts',()=>{
  const stats=summarize([meta('a',10,[['T cell',10]]),meta('b',5,[['B cell',5]])],'b',5)
  assert.deepEqual(stats.items.map(item=>[item.label,item.count]),[['B cell',5]])
})
test('all twenty named types remain separate and unavailable retains the denominator',()=>{
  const stats=summarize([meta('a',20,Array.from({length:20},(_,i)=>[`Type ${i}`,1]))],'',25)
  assert.equal(stats.types,20)
  assert.equal(stats.items.length,21)
  assert.equal(stats.items.filter(item=>item.count===1).length,20)
  assert.equal(stats.items.some(item=>item.label==='Other / grouped annotations'),false)
  assert.equal(stats.items.find(item=>item.label==='Statistics unavailable').count,5)
  assert.equal(stats.items.reduce((n,item)=>n+item.count,0),25)
})

test('merges only spelling and explicit shorthand, preserving source labels and totals',()=>{
  const stats=summarize([meta('a',19,[['B',1],['B cell',2],['NK',1],['natural killer cell',2],['Dendritic',1],['dendritic cell',2],['Monocyte',1],['monocyte',2],['Platelet',1],['platelet',2],['  rare   cell ',2],['rare cell',2]])],'',19)
  assert.equal(stats.types,6)
  assert.equal(stats.items.find(item=>item.label==='B cell').count,3)
  assert.equal(stats.items.find(item=>item.label==='rare cell').count,4)
  assert.equal(stats.items.reduce((sum,item)=>sum+item.count,0),19)
  assert.deepEqual(stats.normalizations.find(item=>item.label==='B cell').variants,[{name:'B',count:1},{name:'B cell',count:2}])
})

test('keeps lineage, tissue, state, and ambiguous abbreviations distinct',()=>{
  const labels=['astrocyte','astrocyte of the cerebral cortex','oligodendrocyte','oligodendrocyte precursor cell','macrophage','microglial cell','CD4 T','CD4-positive, alpha-beta T cell','cycling T cell','T cell','Progenitor','progenitor cell']
  const stats=summarize([meta('a',labels.length,labels.map(label=>[label,1]))],'',labels.length)
  assert.equal(stats.types,labels.length)
})
