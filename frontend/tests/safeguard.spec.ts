import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';

const SCREENSHOT_DIR =
  process.env.PLAYWRIGHT_SCREENSHOT_DIR || 'test-results/screenshots';

test.describe('SafeGuard End-to-End Workflows', () => {
  test('verifies full DB-backed workflows, demo video monitoring, evidence review, and captures screenshots', async ({
    page,
  }) => {
    test.setTimeout(120_000);
    fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });

    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });

    await page.goto('/');
    await page.waitForLoadState('networkidle');

    // 1. Overview (Initial State) & Health Refresh
    await expect(page.getByRole('heading', { name: 'Operational Overview' })).toBeVisible();
    await expect(page.getByText('ONNX Model Ready')).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText('Version: EXP-E-yolo11s-onnx')).toBeVisible();
    await expect(page.getByText('Provider: CPUExecutionProvider')).toBeVisible();
    await expect(page.getByText('opset 17 / 640px')).toBeVisible();
    await expect(page.getByText('Monitoring Sessions (DB)')).toBeVisible();
    await page.getByRole('button', { name: 'Refresh Status' }).click();
    await expect(page.getByText('ONNX Model Ready')).toBeVisible({ timeout: 10_000 });
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '01_overview.png'),
      fullPage: true,
    });

    // 2. Image Analysis (Client MIME validation + Canvas Overlay + OpenCV Visualization)
    await page.getByRole('button', { name: 'Image Analysis' }).click();
    await expect(page.getByRole('heading', { name: 'Image Analysis' })).toBeVisible();

    const uploadInput = page.getByTestId('image-upload-input');
    await uploadInput.setInputFiles({
      name: 'not_an_image.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('invalid-payload'),
    });
    await expect(page.getByText(/Unsupported file format/)).toBeVisible();

    const samplePath = path.resolve(
      process.cwd(),
      'public/examples/ul_ultralytics_ppe__val__24f563c3cd69.jpg',
    );
    await uploadInput.setInputFiles(samplePath);
    await expect(page.getByText(/Unsupported file format/)).toBeHidden();
    await page.getByRole('button', { name: 'Run Inspection' }).click();

    await expect(page.getByText('Detections Returned')).toBeVisible({ timeout: 20_000 });
    await expect(page.getByText('Server Inference / Total')).toBeVisible();
    await expect(page.getByLabel('Bounding box detection overlay')).toBeVisible();
    await page.waitForTimeout(250);
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '02_image_analysis_canvas.png'),
      fullPage: true,
    });

    // Switch to OpenCV server-rendered output (/predict/visualize)
    await page.getByRole('button', { name: 'Server Annotated' }).click();
    const annotatedImg = page.getByAltText('Server-rendered OpenCV annotation output');
    await expect(annotatedImg).toBeVisible();
    await expect
      .poll(async () =>
        annotatedImg.evaluate((el: HTMLImageElement) => el.complete && el.naturalWidth > 0),
      )
      .toBe(true);
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '03_image_analysis_server_annotated.png'),
      fullPage: true,
    });

    // 3. Example Gallery (One-Click Curated Sample Inference)
    await page.getByRole('button', { name: 'Example Gallery' }).click();
    await expect(page.getByRole('heading', { name: 'Example Gallery' })).toBeVisible();
    await page.getByRole('button', { name: 'Run Inference' }).nth(4).click();
    await expect(page.getByText(/Detected \d+ objects in/)).toBeVisible({
      timeout: 20_000,
    });
    await expect(page.getByLabel('Bounding box detection overlay')).toBeVisible();
    await page.waitForTimeout(250);
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '04_example_gallery.png'),
      fullPage: true,
    });

    // 4. Live Monitoring (Demo Video Stream -> Real ONNX + ByteTrack + PostgreSQL Persistence)
    await page.getByRole('button', { name: 'Live Monitoring' }).click();
    await expect(page.getByRole('heading', { name: 'Live Monitoring' })).toBeVisible();
    await expect(page.locator('#demo-video-select')).toBeVisible({ timeout: 10_000 });

    // Start streaming construction.mp4 through the full compliance pipeline
    await page.getByRole('button', { name: 'Start Monitoring' }).click();
    await expect(page.getByText('Session: active')).toBeVisible({ timeout: 15_000 });

    // Wait until sufficient frames and frames-based persistence have run
    await expect
      .poll(
        async () => {
          const txt = await page.getByText('Frame Index').locator('..').innerText();
          return Number(txt.replace(/\D+/g, ''));
        },
        { timeout: 30_000 },
      )
      .toBeGreaterThanOrEqual(30);

    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '05_live_monitoring_demo_video.png'),
      fullPage: true,
    });

    // Test Pause -> Resume -> Stop lifecycle
    await page.getByRole('button', { name: 'Pause Monitoring' }).click();
    await expect(page.getByText('Session: paused')).toBeVisible({ timeout: 10_000 });
    await page.getByRole('button', { name: 'Resume Monitoring' }).click();
    await expect(page.getByText('Session: active')).toBeVisible({ timeout: 10_000 });
    await page.waitForTimeout(600);
    await page.getByRole('button', { name: 'Stop Monitoring' }).click();
    await expect(page.getByRole('button', { name: 'Start Monitoring' })).toBeVisible({
      timeout: 10_000,
    });

    // Also verify switching cleanly to Live Camera mode shows camera controls
    await page.getByRole('button', { name: 'Live Camera' }).click();
    await expect(page.getByRole('button', { name: 'Start Camera' })).toBeVisible();
    await page.getByRole('button', { name: 'Demo Video Stream' }).click();

    // 5. Alert History & Evidence Modal (including browser refresh persistence!)
    await page.locator('aside').getByRole('button', { name: /Alert History/ }).click();
    await expect(
      page.getByRole('heading', { name: 'Alert History & Human Review Queue' }),
    ).toBeVisible();

    const alertRows = page.locator('tbody tr');
    await expect(alertRows.first()).toBeVisible({ timeout: 15_000 });

    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '06_alert_history.png'),
      fullPage: true,
    });

    // Open Evidence Modal on first persisted alert
    await alertRows.first().getByRole('button', { name: 'Inspect & Review' }).click();
    const modalDialog = page.getByRole('dialog');
    await expect(modalDialog).toBeVisible();
    await expect(modalDialog.getByRole('button', { name: 'Annotated Frame' })).toBeVisible();
    await expect(modalDialog.getByRole('button', { name: 'Original Frame' })).toBeVisible();

    // Verify evidence image loads cleanly
    const modalImg = modalDialog.locator('img').first();
    await expect(modalImg).toBeVisible();
    await expect
      .poll(async () =>
        modalImg.evaluate((el: HTMLImageElement) => el.complete && el.naturalWidth > 0),
      )
      .toBe(true);

    // Add notes and confirm violation
    await modalDialog.locator('#review-notes').fill('Verified missing hard hat in E2E audit.');
    await modalDialog.getByRole('button', { name: 'Confirm violation' }).click();
    await expect(modalDialog.getByText('Confirmed violation')).toBeVisible({ timeout: 10_000 });

    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '06b_alert_detail_modal.png'),
      fullPage: true,
    });
    await modalDialog.getByRole('button', { name: 'Close alert detail' }).click();

    // If a second alert exists, test marking false alarm and verifying Dismissed filter retains it
    const totalRows = await alertRows.count();
    if (totalRows > 1) {
      await alertRows.nth(1).getByRole('button', { name: 'Inspect & Review' }).click();
      const secondDialog = page.getByRole('dialog');
      await expect(secondDialog).toBeVisible();
      await secondDialog.locator('#dismissal-reason').selectOption('occlusion');
      await secondDialog.locator('#review-notes').fill('Dismissed in automated audit check.');
      await secondDialog.getByRole('button', { name: 'Mark false alarm' }).click();
      await expect(secondDialog.getByText('Marked false alarm')).toBeVisible({ timeout: 10_000 });
      await secondDialog.getByRole('button', { name: 'Close alert detail' }).click();

      await page.getByRole('button', { name: /Dismissed \(/ }).click();
      await expect(alertRows.first()).toBeVisible();
      await page.getByRole('button', { name: /All \(/ }).click();
    }

    // 6. Operational & Session Analytics (DB + Recharts)
    await page.getByRole('button', { name: 'Analytics' }).click();
    await expect(
      page.getByRole('heading', { name: 'Operational & Session Analytics' }),
    ).toBeVisible();
    await expect(page.locator('.recharts-responsive-container svg').first()).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByText('Persisted Sessions Breakdown')).toBeVisible();
    await page.waitForTimeout(300);
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '07_analytics.png'),
      fullPage: true,
    });

    // 7. Model & Operational Monitoring
    await page.getByRole('button', { name: 'Model Monitoring' }).click();
    await expect(
      page.getByRole('heading', { name: 'Model & Operational Monitoring' }),
    ).toBeVisible();
    await expect(page.getByText('Out of')).toBeVisible();
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '08_model_monitoring.png'),
      fullPage: true,
    });

    // 8. Settings & Model Information
    await page.getByRole('button', { name: 'Settings & Model' }).click();
    await expect(
      page.getByRole('heading', { name: 'Settings & Model Information' }),
    ).toBeVisible();
    await expect(page.getByText('safeguard_yolo11s.onnx')).toBeVisible();
    await expect(page.getByText('4: no_helmet')).toBeVisible();
    await page.locator('#conf-slider').fill('0.35');
    await expect(page.getByText('0.35')).toBeVisible();
    await page.getByRole('button', { name: 'Restore Model Defaults' }).click();
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '09_settings_model_info.png'),
      fullPage: true,
    });

    // 9. Overview (Populated DB Sessions & Alerts Summary)
    await page.getByRole('button', { name: 'Overview' }).click();
    await expect(page.getByRole('heading', { name: 'Operational Overview' })).toBeVisible();
    await expect(page.getByText('Monitoring Session History')).toBeVisible();
    await expect(page.locator('tbody tr').first()).toBeVisible({ timeout: 10_000 });
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '10_overview_populated.png'),
      fullPage: true,
    });

    // 10. Reload browser to verify full PostgreSQL & evidence persistence across page refresh
    await page.reload();
    await page.waitForLoadState('networkidle');
    await expect(page.getByText('Monitoring Session History')).toBeVisible();
    await expect(page.locator('tbody tr').first()).toBeVisible({ timeout: 10_000 });
    await page.locator('aside').getByRole('button', { name: /Alert History/ }).click();
    await expect(page.locator('tbody tr').first()).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole('button', { name: /Confirmed \(/ })).toBeVisible();

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
