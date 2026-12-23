import { execFileSync } from 'node:child_process';
import { copyFile } from 'node:fs/promises';

// Publish the union only after all three backends pass without loading full binaries.
for (const stage of ['--profile', '--verify-profile']) {
  for (const backend of ['wasm', 'auto', 'webgpu']) {
    console.log(stage, backend);
    execFileSync(process.execPath, ['scripts/browser-tests.mjs', stage], {
      stdio: 'inherit',
      env: {
        ...process.env,
        BACKEND: backend,
        BROWSER_REPORT: `test-results/wasmshake/${stage.slice(2)}-${backend}.json`,
      },
    });
  }
}
await copyFile('test-results/wasmshake/profiles.json', 'assets/profiles.json');
console.log('Profiles updated. Run npm run assets to regenerate the runtime.');
