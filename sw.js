// Lưu sẵn mọi tệp để ứng dụng chạy được khi không có mạng
const V='bsvr-v6';
const FILES=['./','index.html','config.js','diseases.json','pests.json','nutrition.json','labels.json','pest_labels.json','plant_disease.onnx','pest.onnx','manifest.webmanifest','icons/icon-192.png','icons/icon-512.png','lib/ort.wasm.min.js','lib/ort-wasm-simd-threaded.wasm','lib/ort-wasm-simd-threaded.mjs'];
self.addEventListener('install',e=>e.waitUntil(caches.open(V).then(c=>c.addAll(FILES)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==V).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
  const u=new URL(e.request.url);
  if(e.request.method!=='GET'||u.origin!==location.origin)return;
  e.respondWith(caches.match(e.request,{ignoreSearch:true}).then(r=>r||fetch(e.request)));
});
