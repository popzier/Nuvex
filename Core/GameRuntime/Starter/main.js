import * as THREE from 'three';
import {createWorld} from './src/world.js';
const canvas=document.querySelector('#game');
const {renderer,scene,camera,controls}=createWorld(canvas);
const ray=new THREE.Raycaster(),pointer=new THREE.Vector2();
const stars=[];let score=0,down={x:0,y:0};
const best=Number(localStorage.getItem('star_best')||0);
document.querySelector('#best').textContent='最佳 '+best;
export function reset(){for(const star of stars)scene.remove(star);stars.length=0;score=0;document.querySelector('#score').textContent='0';document.querySelector('#status').textContent='找到散落在岛上的 8 颗星球';
  for(let i=0;i<8;i++){
    const angle=i*Math.PI/4,r=1.8+(i%2)*1.2;
    const star=new THREE.Mesh(new THREE.IcosahedronGeometry(.28,1),new THREE.MeshStandardMaterial({color:0xffcd62,metalness:.35,roughness:.25,emissive:0x88500a,emissiveIntensity:.3}));
    star.position.set(Math.cos(angle)*r,.6+(i%3)*.35,Math.sin(angle)*r);star.userData.base=star.position.y;star.castShadow=true;stars.push(star);scene.add(star);
  }
}
export function collect(star) {
  if(!star || !star.visible)return;star.visible=false;score++;
  document.querySelector('#score').textContent=score;
  const saved=Math.max(Number(localStorage.getItem('star_best')||0),score);localStorage.setItem('star_best',String(saved));document.querySelector('#best').textContent='最佳 '+saved;
  if(score===8)document.querySelector('#status').textContent='全部找到！点击重新开始再挑战一次。';
}
export function getScore(){return score}
export {stars};
canvas.addEventListener('pointerdown',e=>{down={x:e.clientX,y:e.clientY}});
canvas.addEventListener('pointerup',e=>{
  if(Math.hypot(e.clientX-down.x,e.clientY-down.y)>8)return;
  const rect=canvas.getBoundingClientRect();pointer.set((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1);ray.setFromCamera(pointer,camera);
  const hit=ray.intersectObjects(stars.filter(s=>s.visible))[0];if(hit)collect(hit.object);
});
document.querySelector('#reset').addEventListener('click',reset);reset();
function frame(t){for(const star of stars){star.rotation.y=t*.001;star.position.y=star.userData.base+Math.sin(t*.002+star.id)*.08}controls.update();renderer.render(scene,camera);requestAnimationFrame(frame)}
requestAnimationFrame(frame);
