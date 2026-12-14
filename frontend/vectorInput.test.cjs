const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const vm = require('node:vm')
const ts = require('typescript')
const compiled = ts.transpileModule(fs.readFileSync('src/vectorInput.ts', 'utf8'), {compilerOptions: {module: ts.ModuleKind.CommonJS}}).outputText
const context = {exports: {}}
vm.runInNewContext(compiled, context)
const parse = text => JSON.parse(JSON.stringify(context.exports.parseVectorInput(text)))
test('accepts a single text vector with scientific notation and common separators', () => {
  assert.deepEqual(parse('1, -2; .5\n1e-3'), {vector: [1,-2,.5,.001]})
})
test('accepts JSON arrays and explicit model metadata', () => {
  assert.deepEqual(parse('[1,2]'), {vector:[1,2]})
  assert.deepEqual(parse('{"model_id":"model-v1","vector":[1,2]}'), {vector:[1,2],modelId:'model-v1'})
})
test('rejects matrices, mixed types, missing values, malformed JSON and headers', () => {
  for (const value of ['[[1,2]]','[1,null]','[1,"2"]','{"vector":null}','[1,]','NaN,2','Infinity 1','gene,1','', '0x10 2']) assert.throws(() => parse(value))
})
