import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const sdk = readFileSync(new URL('../Core/Runtime/native-sdk.js', import.meta.url), 'utf8');
function run(program) {
  return vm.runInNewContext(`(function(data, stored) {
    'use strict';
    const collections = Object.assign(Object.create(null), stored);
    ${sdk}
    ${program}
  })({}, {})`, {}, { timeout: 1000 });
}

test('state, events and render nodes run without an Apple host', () => {
  const output = run(`
    const count = State('count', 0);
    function render() { return VStack({children:[Text(count.value), Button('Add', {onTap:()=>count.value++})]}); }
    const before = visit(render());
    actions[0]();
    actions = []; size = 0;
    const after = visit(render());
    return JSON.stringify({before:before.children[0].text, after:after.children[0].text, state:data.count});
  `);
  assert.deepEqual(JSON.parse(output), { before: '0', after: '1', state: 1 });
});

test('unsupported components are rejected by the shared SDK', () => {
  assert.throws(() => run(`return visit({type:'UnknownComponent'});`));
});

test('navigation state stays inside the shared runtime', () => {
  const output = run(`const routes = {home:()=>({name:'home'}), detail:params=>({name:'detail',params})};
    Navigation.push('detail', {id:7});
    const detail = Navigation(routes); Navigation.back();
    return JSON.stringify({detail, home:Navigation(routes)});`);
  const state = JSON.parse(output);
  assert.equal(state.detail.name, 'detail');
  assert.equal(state.detail.params.id, 7);
  assert.equal(state.home.name, 'home');
});
