import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
export function createWorld(canvas) {
  const renderer = new THREE.WebGLRenderer({canvas,antialias:true,alpha:false});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.shadowMap.enabled=true;
  const scene=new THREE.Scene();scene.background=new THREE.Color('#dceaf4');scene.fog=new THREE.Fog('#dceaf4',18,36);
  const camera=new THREE.PerspectiveCamera(48,1,0.1,100);camera.position.set(8,7,11);
  const controls=new OrbitControls(camera,canvas);controls.target.set(0,0,0);controls.enableDamping=true;controls.maxPolarAngle=Math.PI*.46;controls.minDistance=6;controls.maxDistance=18;
  scene.add(new THREE.HemisphereLight(0xe8f8ff,0x45644e,2.4));
  const light=new THREE.DirectionalLight(0xfff4df,3);light.position.set(5,12,7);light.castShadow=true;scene.add(light);
  const island=new THREE.Mesh(new THREE.CylinderGeometry(5,3.8,1.4,64),new THREE.MeshStandardMaterial({color:0x7cad8f,roughness:.9}));island.position.y=-.8;island.receiveShadow=true;scene.add(island);
  for(let i=0;i<7;i++){
    const angle=i*2.4,tree=new THREE.Mesh(new THREE.ConeGeometry(.45,1.7,7),new THREE.MeshStandardMaterial({color:0x37756d}));
    tree.position.set(Math.cos(angle)*3.9,.65,Math.sin(angle)*3.9);tree.castShadow=true;scene.add(tree);
  }
  function resize(){const w=canvas.clientWidth,h=canvas.clientHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix()}
  addEventListener('resize',resize);resize();
  return {THREE,renderer,scene,camera,controls};
}
