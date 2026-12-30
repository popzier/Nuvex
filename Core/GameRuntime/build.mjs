import {cp, mkdir, readFile, writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
const root = new URL('.', import.meta.url);
const pkg = JSON.parse(await readFile(new URL('node_modules/three/package.json', root), 'utf8'));
const output = new URL('Bundled/three/', root);
await mkdir(output, {recursive:true});
for (const folder of ['build','src','examples/jsm','examples/fonts']) {
  await cp(new URL('node_modules/three/'+folder, root), new URL(folder+'/', output), {recursive:true});
}
await cp(new URL('node_modules/three/LICENSE', root), new URL('LICENSE', output));
await writeFile(new URL('version.json',output), JSON.stringify({name:'three',version:pkg.version},null,2));
console.log(`Bundled Three.js ${pkg.version} at ${fileURLToPath(output)}`);
