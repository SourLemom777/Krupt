import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { computePaperHorizonProgress } from './PaperHorizonVeil.tsx';

describe('PaperHorizonVeil progress & readiness', () => {
  it('computes proportional progress before readiness threshold', () => {
    const res = computePaperHorizonProgress(0, 25, false);
    assert.equal(res.ratio, 0);
    assert.equal(res.ready, false);

    const mid = computePaperHorizonProgress(4, 25, false);
    assert.ok(Math.abs(mid.ratio - 4 / 25) < 1e-6);
    assert.equal(mid.ready, false);
  });

  it('marks ready at 9 streamed chunks or target clamp and boosts ratio to >= 0.85', () => {
    const nine = computePaperHorizonProgress(9, 25, false);
    assert.equal(nine.ready, true);
    assert.equal(nine.ratio, 0.85);

    const full = computePaperHorizonProgress(25, 25, false);
    assert.equal(full.ready, true);
    assert.equal(full.ratio, 1);

    const smallTarget = computePaperHorizonProgress(4, 4, false);
    assert.equal(smallTarget.ready, true);
    assert.equal(smallTarget.ratio, 1);
  });

  it('handles zero chunksTarget and safetyTimedOut cleanly', () => {
    const zeroTarget = computePaperHorizonProgress(0, 0, false);
    assert.equal(zeroTarget.ready, false);
    assert.equal(zeroTarget.ratio, 0);

    const timedOut = computePaperHorizonProgress(2, 25, true);
    assert.equal(timedOut.ready, true);
    assert.equal(timedOut.ratio, 0.85);
  });
});

describe('Dual-Mode HUD & PauseDrawer UI invariants', () => {
  it('keeps backdrop-filter: blur() completely off live HUD and TouchControls', () => {
    const appSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/App.tsx'), 'utf8');
    const touchSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/components/TouchControls.tsx'), 'utf8');
    const veilSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/components/PaperHorizonVeil.tsx'), 'utf8');
    assert.equal(appSrc.includes('backdrop-blur'), false);
    assert.equal(touchSrc.includes('backdrop-blur'), false);
    assert.equal(veilSrc.includes('backdrop-blur'), false);
  });

  it('reserves light backdrop-blur-[2px] strictly on PauseDrawer backdrop and preserves 300px drawer', () => {
    const drawerSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/components/PauseDrawer.tsx'), 'utf8');
    assert.ok(drawerSrc.includes('w-[300px]'));
    assert.ok(drawerSrc.includes('backdrop-blur-[2px]'));
    assert.ok(drawerSrc.includes('Confirm New World'));
  });
});
