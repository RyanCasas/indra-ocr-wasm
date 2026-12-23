/** Headless CI runner for the same harness used by the collaborative preview. */
import { chromium, firefox, webkit } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
import { serve } from './serve.mjs';
import { dirname } from 'node:path';
const reportFile=process.env.BROWSER_REPORT??'test-results/browser.json';
const browserType={chromium,firefox,webkit}[process.env.BROWSER??'chromium'];
const profiling = process.argv.includes('--profile');
const verifying = process.argv.includes('--verify-profile');
const backend = process.env.BACKEND ?? (profiling || verifying ? 'wasm' : 'auto');
if (!browserType) throw new Error('BROWSER must be chromium, firefox or webkit');
if (!['auto','webgpu','wasm'].includes(backend)) throw new Error('BACKEND must be auto, webgpu or wasm');
let profile;
if (profiling || verifying) {
  const { profiler, candidates } = await import('./profile-wasm.mjs');
  profile = profiling ? await profiler(backend) : await candidates();
}
const server=await serve(0, profile);
let browser;
try {
  browser=await browserType.launch({headless:true,args:JSON.parse(process.env.BROWSER_ARGS??'[]')});
  const page=await browser.newPage();
  if (profile?.collect) page.on('console', profile.collect);
  let dispatched = false;
  if (profile) page.on('console', message => {
    if (message.text() === 'WebGPU dispatch') dispatched = true;
    if (/PASS|failed|Error/.test(message.text())) console.log(message.text().slice(0,200));
  });
  const errors=[];
  page.on('pageerror',error=>errors.push(error.stack ?? String(error)));
  // The full runtime is self-hosted: any external fetch is a test failure.
  const port=server.address().port;
  const origin=`http://localhost:${port}`;
  await page.context().route('**/*',route=>{
    const url=route.request().url();
    if (url.startsWith(origin+'/runtime/full/')) errors.push('Unexpected full runtime fallback: '+url);
    if (url.startsWith(origin+'/')||url.startsWith('blob:')) return route.continue();
    errors.push(`Unexpected external request: ${url}`);return route.abort();
  });
  const productionRequests=[];
  const collect=request=>productionRequests.push(request.url());
  page.on('request',collect);
  const response=await page.goto(origin+'/tests/browser.html');
  const headers=response.headers();
  if(headers['cross-origin-opener-policy']||headers['cross-origin-embedder-policy']) {
    throw new Error('Browser tests must run without COOP/COEP headers');
  }
  const isolation=await page.evaluate(()=>({crossOriginIsolated,
    sharedArrayBufferAvailable:typeof SharedArrayBuffer!=='undefined',
    serviceWorkerControlled:!!navigator.serviceWorker?.controller}));
  if(isolation.crossOriginIsolated||isolation.serviceWorkerControlled) {
    throw new Error('Browser tests must run without cross-origin isolation or a service worker');
  }
  console.log('Browser environment: '+JSON.stringify(isolation));
  const production=await page.evaluate(async backend=>{
    const {createIndra}=await import('/dist/index.js');
    const engine=await createIndra({backend});
    try {
      const bytes=await (await fetch('/tests/fixtures/scan.png')).arrayBuffer();
      const pages=await engine.convert(bytes);
      if(pages.length!==1||pages[0].source!=='ocr'||!pages[0].lines.length)throw new Error('Production OCR smoke test failed');
      return {pages:pages.length,source:pages[0].source};
    } finally {engine.dispose();}
  },backend);
  page.off('request',collect);
  const testPackages=productionRequests.filter(url=>/\/(pillow|pytest)[-_][^/]*\.whl$/i.test(new URL(url).pathname));
  if(testPackages.length)throw new Error('Production conversion loaded test-only packages: '+testPackages.join(', '));
  production.testOnlyPackagesLoaded=false;
  const skipTiny = !!profile && backend === 'webgpu' && await page.evaluate(async () =>
    !(await navigator.gpu?.requestAdapter())?.features.has('shader-f16'));
  if (skipTiny) console.log('Forced WebGPU requires shader-f16 for Tiny. Testing Tiny in auto and WASM modes only.');
  await page.evaluate(({backend,skipTiny})=>{void window.runTests({backend},skipTiny);},{backend,skipTiny});
  await page.waitForFunction(()=>['passed','failed'].includes(window.testState?.status),null,{timeout:profiling || verifying ? 1200000 : 180_000});
  const result=await page.evaluate(()=>window.testState);
  await mkdir(dirname(reportFile),{recursive:true});
  await writeFile(reportFile,JSON.stringify({browser:browserType.name(),backend,isolation,production,errors,...result},null,2));
  console.log(result.logs.map(l=>l.message).filter(s=>s.includes('passed')||s.includes('skipped')).join('\n'));
  for(const r of result.parity??[])console.log(`${r.suite}/${r.file}: ${r.pages} pages, ${r.differences.length} differences`);
  if(result.status!=='passed'||errors.length)throw new Error(result.error??errors.join('\n'));
  if (profile && backend !== 'wasm' && !dispatched) throw new Error('No WebGPU compute dispatch observed');
  await profile?.save();
  console.log('Browser parity and lifecycle checks passed.');
} finally {await browser?.close();await new Promise(resolve=>server.close(resolve));}
