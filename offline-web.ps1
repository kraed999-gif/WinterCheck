param(
    [switch]$SelfTest,
    [switch]$Demo,
    [string]$PreviewPath,
    [ValidateSet('tire', 'extinguisher', 'triangle', 'plate', 'brake', 'all')][string]$StartMode = 'tire'
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms, System.Drawing

$vendor = Join-Path $PSScriptRoot 'vendor'
$architecture = [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString().ToLowerInvariant()
$null = [Runtime.InteropServices.NativeLibrary]::Load((Join-Path $vendor "win-$architecture/WebView2Loader.dll"))
Add-Type -Path (Join-Path $vendor 'Microsoft.Web.WebView2.Core.dll')
Add-Type -Path (Join-Path $vendor 'Microsoft.Web.WebView2.WinForms.dll')

$form = [Windows.Forms.Form]::new()
$form.Text = 'محطة فحص الشتاء'
$form.ClientSize = [Drawing.Size]::new(1040, 902)
$form.MinimumSize = [Drawing.Size]::new(460, 500)
$form.StartPosition = 'CenterScreen'
$view = [Microsoft.Web.WebView2.WinForms.WebView2]::new()
$view.Dock = 'Fill'
$view.DefaultBackgroundColor = [Drawing.ColorTranslator]::FromHtml('#F1F5F3')
$view.CreationProperties = [Microsoft.Web.WebView2.WinForms.CoreWebView2CreationProperties]::new()
$profile = if ($SelfTest) { "WinterInspection-Test-$PID" } elseif ($Demo) {
    "WinterInspection-Demo-$PID"
} else { 'WinterInspection' }
$view.CreationProperties.UserDataFolder = Join-Path ([IO.Path]::GetTempPath()) $profile
$form.Controls.Add($view)

$origin = 'https://inspection.local'
$landing = if ($StartMode -eq 'tire') { "$origin/" } else { "$origin/?mode=$StartMode" }
$validModes = @('tire', 'extinguisher', 'triangle', 'plate', 'brake', 'all')
$script:failure = $null
$script:testResult = $null
$script:previewTask = $null
$script:previewStream = $null

function Set-Response($Request, [int]$Code, [string]$Type, [byte[]]$Body) {
    $stream = [IO.MemoryStream]::new($Body, $false)
    $phrase = if ($Code -eq 200) { 'OK' } else { 'Request failed' }
    $Request.Response = $view.CoreWebView2.Environment.CreateWebResourceResponse(
        $stream, $Code, $phrase, "Content-Type: $Type")
}

function Invoke-LocalAnalysis($Request, [string]$Mode) {
    $image = [IO.Path]::GetTempFileName()
    try {
        $body = [IO.MemoryStream]::new()
        try {
            $buffer = [byte[]]::new(65536)
            while (($read = $Request.Content.Read($buffer, 0, $buffer.Length)) -gt 0) {
                if ($body.Length + $read -gt 8MB) { throw 'Image exceeds 8 MB.' }
                $body.Write($buffer, 0, $read)
            }
            [IO.File]::WriteAllBytes($image, $body.ToArray())
        } finally { $body.Dispose() }
        $result = & pwsh -NoProfile -File (Join-Path $PSScriptRoot 'start.ps1') -Analyze $image -Mode $Mode
        if ($LASTEXITCODE -ne 0) { throw 'Prediction failed.' }
        return [Text.Encoding]::UTF8.GetBytes(($result -join [Environment]::NewLine))
    } finally { [IO.File]::Delete($image) }
}

$view.add_CoreWebView2InitializationCompleted({
    param($sender, $event)
    if (-not $event.IsSuccess) {
        $script:failure = $event.InitializationException
        $form.Close()
        return
    }
    $browser = $sender.CoreWebView2
    $browser.Settings.AreDevToolsEnabled = $false
    $browser.add_NavigationStarting({
        param($web, $navigation)
        $target = [uri]$navigation.Uri
        $navigation.Cancel = $navigation.Uri -ne $landing -and
            $target.GetLeftPart([UriPartial]::Authority) -ne $origin
        if (!$navigation.Cancel -and $navigation.Uri -ne $landing) {
            $navigation.Cancel = $target.AbsolutePath -notin @('/', '/wintercheck-report.html', '/wintercheck-dashboard.html')
        }
    })
    $browser.AddWebResourceRequestedFilter("$origin/*", 'All', 'All')
    $browser.add_WebResourceRequested({
        param($web, $request)
        try {
            $uri = [uri]$request.Request.Uri
            $mode = $uri.Query -replace '^\?mode=', ''
            if (-not $mode) { $mode = 'tire' }
            switch ($uri.AbsolutePath) {
                '/' { Set-Response $request 200 'text/html; charset=utf-8' ([IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'index.html'))) }
                '/wintercheck-report.html' { Set-Response $request 200 'text/html; charset=utf-8' ([IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'wintercheck-report.html'))) }
                '/wintercheck-dashboard.html' { Set-Response $request 200 'text/html; charset=utf-8' ([IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'wintercheck-dashboard.html'))) }
                '/assets/NotoSansArabic.ttf' { Set-Response $request 200 'font/ttf' ([IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'assets/NotoSansArabic.ttf'))) }
                '/api/sample' {
                    if ($mode -notin $validModes) { throw 'Unsupported mode.' }
                    $sample = Join-Path $PSScriptRoot "model/${mode}_sample.jpg"
                    if ($mode -eq 'triangle') {
                        $triangleSample = Join-Path $PSScriptRoot 'model/triangle_run/sample.jpg'
                        $triangleMetrics = Join-Path $PSScriptRoot 'model/triangle_run/held_out_metrics.json'
                        if ((Test-Path -LiteralPath $triangleSample) -and (Test-Path -LiteralPath $triangleMetrics)) {
                            $sample = $triangleSample
                        }
                    }
                    if ($mode -eq 'plate') {
                        $plateSample = Join-Path $PSScriptRoot 'model/plate_jordan_target80/sample.jpg'
                        $plateReport = Join-Path $PSScriptRoot 'model/plate_jordan_target80/held_out_metrics.json'
                        if ((Test-Path -LiteralPath $plateSample) -and (Test-Path -LiteralPath $plateReport)) {
                            $plateSettings = Get-Content -LiteralPath $plateReport -Raw | ConvertFrom-Json
                            $plateWeights = Join-Path (Split-Path $plateReport) $plateSettings.checkpoint
                            if (Test-Path -LiteralPath $plateWeights) { $sample = $plateSample }
                        }
                    }
                    Set-Response $request 200 'image/jpeg' ([IO.File]::ReadAllBytes($sample))
                }
                '/api/predict' {
                    if ($mode -notin $validModes -or $request.Request.Method -ne 'POST') { throw 'Invalid request.' }
                    Set-Response $request 200 'application/json' (Invoke-LocalAnalysis $request.Request $mode)
                }
                default { Set-Response $request 404 'text/plain' ([byte[]]::new(0)) }
            }
        } catch {
            if ($SelfTest) { [Console]::Error.WriteLine($_.ToString()) }
            $message = [Text.Encoding]::UTF8.GetBytes('{"error":"تعذّر إتمام الطلب. جرّب صورة JPG أو PNG بحجم أقل من 8 ميغابايت."}')
            Set-Response $request 422 'application/json; charset=utf-8' $message
        }
    })
    if ($SelfTest -or $Demo) {
        $browser.add_WebMessageReceived({
            param($web, $message)
            $script:testResult = $message.TryGetWebMessageAsString()
            if ($Demo -and -not $SelfTest) {
                $timer.Stop()
                if ($script:testResult -eq 'Inspection stages and analysis modes OK') {
                    $form.Text = 'محطة فحص الشتاء | اكتمل عرض الفحوصات'
                } else {
                    $form.Text = 'محطة فحص الشتاء | تعذّر إكمال العرض'
                    [Console]::Error.WriteLine($script:testResult)
                }
                return
            }
            if ($PreviewPath -and $script:testResult -eq 'Inspection stages and analysis modes OK') {
                $script:previewStream = [IO.File]::Create($PreviewPath)
                $script:previewTask = $web.CapturePreviewAsync('Png', $script:previewStream)
                return
            }
            $form.Close()
        })
        $browser.add_DOMContentLoaded({
            param($web, $ready)
            $sequence = @'
(async () => {
  const report = message => window.chrome.webview.postMessage(message);
  const byId = id => document.getElementById(id);
  const delay = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));
  const wait = async (test, finished, phase) => {
    for (let count = 0; count < 250; count++) {
      if (test()) return;
      if (finished()) break;
      await delay(100);
    }
    throw Error(phase + ': ' + byId('status').textContent);
  };
  try {
    const font = await document.fonts.load('16px "Noto Sans Arabic"');
    if (!font.length || byId('sample').hidden || !byId('run').hidden) throw Error('Start layout failed.');
    const picker = byId('mode');
    const initialMode = picker.value;
    const modes = [initialMode, ...['tire', 'extinguisher', 'triangle', 'plate', 'brake', 'all'].filter(mode => mode !== initialMode)];
    const sample = byId('sample');
    const run = byId('run');
    const restart = byId('restart');
    if (!demo) {
      const upload = byId('upload');
      const error = byId('upload-error');
      const selectFile = file => {
        const list = new DataTransfer();
        list.items.add(file);
        upload.files = list.files;
        upload.dispatchEvent(new Event('change'));
      };
      for (const [name, file] of [
        ['corrupt image', new File(['not an image'], 'broken.jpg', {type:'image/jpeg'})],
        ['oversized image', new File([new Uint8Array(8 * 1024 * 1024 + 1)], 'large.jpg', {type:'image/jpeg'})]
      ]) {
        selectFile(file);
        await wait(() => !error.hidden && !upload.disabled, () => false, name);
        if (!run.hidden || document.activeElement !== upload) throw Error(name + ' recovery failed.');
      }
      const response = await fetch('/api/sample?mode=' + initialMode);
      const image = await response.blob();
      selectFile(new File([image], 'upload.jpg', {type:'image/jpeg'}));
      await wait(() => !run.hidden && !run.disabled, () => false, 'valid upload');
      if (!error.hidden || document.activeElement !== run) throw Error('Upload did not focus analysis.');
      const originalFetch = window.fetch;
      window.fetch = (path, options) => String(path).startsWith('/api/predict') ?
        Promise.reject(new TypeError('Test connection unavailable')) : originalFetch(path, options);
      try {
        run.click();
        await wait(() => byId('status').dataset.state === 'error' && !run.disabled,
          () => false, 'analysis error recovery');
        if (run.hidden || byId('preview-wrap').hidden || error.hidden ||
            document.querySelector('.quick-steps [aria-current=step]')?.dataset.step !== 'preview') {
          throw Error('Connection error did not preserve the image and retry action.');
        }
      } finally {
        window.fetch = originalFetch;
      }
      byId('change-image').click();
      if (sample.hidden || !run.hidden || document.activeElement !== upload) throw Error('Change image failed.');
    }
    for (const [index, mode] of modes.entries()) {
      document.querySelector('[data-mode="' + mode + '"]').click();
      const active = document.querySelector('.mode-button[aria-pressed=true]');
      if (picker.value !== mode || active?.dataset.mode !== mode) throw Error('Mode selector failed.');
      if (demo) await delay(600);
      sample.click();
      await wait(() => !run.hidden && !run.disabled, () => !sample.disabled, mode + ' sample');
      if (document.querySelector('.quick-steps [aria-current=step]')?.dataset.step !== 'preview') {
        throw Error('Preview step not announced.');
      }
      if (demo) await delay(750);
      const previous = document.querySelector('#history .record');
      run.click();
      await wait(() => !restart.hidden, () => !run.disabled, mode + ' analysis');
      const latest = document.querySelector('#history .record');
      if (document.querySelector('.quick-steps [aria-current=step]')?.dataset.step !== 'result') {
        throw Error('Result step not announced.');
      }
      if (document.activeElement !== byId('result-heading')) throw Error('Result focus failed.');
      if (!latest || latest === previous) throw Error(mode + ' history did not update.');
      const entry = JSON.parse(localStorage.getItem('tire-inspections'))[0];
      const shown = latest.querySelector('.record-confidence')?.textContent;
      if (!['all','brake'].includes(mode) && (!Number.isFinite(entry?.confidence) || entry.confidence < 0 || entry.confidence > 1 ||
          !shown?.endsWith(new Intl.NumberFormat('ar-JO', {style:'percent', maximumFractionDigits:1}).format(entry.confidence)))) {
        throw Error(mode + ' confidence missing from history.');
      }
      if (mode !== 'tire' && byId('bounds').hidden) throw Error(mode + ' marker did not render.');
      if (mode === 'brake' && (!byId('bounds').querySelector('[data-label="brake_vehicle"]') ||
          byId('brake-metrics').hidden || entry.confidence !== null || !entry.result.includes('مضاءة'))) {
        throw Error('Brake result or evaluation display failed.');
      }
      if (mode === 'all') {
        const markers = [...byId('bounds').children];
        for (const label of ['extinguisher', 'triangle', 'plate']) {
          if (!markers.some(marker => marker.dataset.label === label && marker.textContent.trim()) ||
              !entry.detections.some(hit => hit.label === label && Number.isFinite(hit.confidence))) {
            throw Error(label + ' was missing from the combined result.');
          }
        }
      }
      if (index !== modes.length - 1) {
        if (demo) await delay(2300);
        restart.click();
        if (sample.hidden || !run.hidden) throw Error('Reset failed.');
      }
    }
    if (!demo) {
      const opener = byId('open-report');
      const form = byId('report-form');
      const preview = byId('report-document');
      const attach = byId('add-to-report');
      opener.click();
      if (byId('report-page').hidden || !byId('inspection-page').hidden ||
          opener.getAttribute('aria-current') !== 'page') throw Error('Report navigation failed.');
      if (!byId('vehicle-report').open || form.checkValidity() || !preview.hidden) throw Error('Report start failed.');
      form.elements.namedItem('plate').value = '12-12345';
      form.elements.namedItem('notes').value = '<test> فحص يدوي';
      attach.click();
      if (!attach.disabled || byId('attached-results').children.length !== 1) throw Error('Report attachment failed.');
      form.requestSubmit();
      if (preview.hidden || !byId('report-facts').textContent.includes('12-12345') ||
          byId('document-results').tBodies[0].rows.length !== 1 ||
          byId('document-notes').textContent !== '<test> فحص يدوي') throw Error('Report preview failed.');
      const originalPrint = window.print;
      let printed = false;
      window.print = () => { printed = true; };
      byId('print-report').click();
      window.print = originalPrint;
      if (!printed) throw Error('Report print action failed.');
      byId('save-to-dashboard').click();
      byId('open-dashboard').click();
      if (byId('dashboard').hidden || byId('dash-rows').rows.length !== 1 ||
          JSON.parse(localStorage.getItem('gp-vehicle-reports-v1'))[0].plate !== '12-12345') {
        throw Error('Dashboard registration failed.');
      }
      const search = byId('dash-search');
      search.value = '١٢١٢٣٤٥';
      search.dispatchEvent(new Event('input'));
      if (byId('dash-rows').rows.length !== 1) throw Error('Arabic plate search failed.');
      byId('dash-rows').querySelector('button').click();
      if (!byId('dash-dialog').open || !byId('dash-detail').textContent.includes('<test> فحص يدوي')) {
        throw Error('Dashboard details failed.');
      }
      byId('dash-change-status').click();
      const filter = byId('dash-filter');
      filter.value = 'pending';
      filter.dispatchEvent(new Event('change'));
      if (!byId('dash-table').hidden) throw Error('Dashboard status filtering failed.');
      filter.value = 'reviewed';
      filter.dispatchEvent(new Event('change'));
      if (byId('dash-rows').rows.length !== 1 || !JSON.parse(localStorage.getItem('gp-vehicle-reports-v1'))[0].reviewed) {
        throw Error('Dashboard review status failed.');
      }
      document.querySelector('[data-dash-filter="pending"]').click();
      if (filter.value !== 'pending' || !byId('dash-table').hidden) throw Error('Dashboard quick filter failed.');
      byId('dash-clear').click();
      if (search.value || filter.value || byId('dash-table').hidden) throw Error('Dashboard clear filters failed.');
      byId('back-to-inspection').click();
      if (byId('inspection-page').hidden || !byId('report-page').hidden ||
          byId('open-inspection').getAttribute('aria-current') !== 'page') throw Error('Inspection navigation failed.');
      opener.click();
      byId('attached-results').querySelector('button').click();
      form.requestSubmit();
      if (!byId('document-results').hidden || byId('document-empty').hidden) throw Error('Report removal failed.');
      form.reset();
      const fakeCamera = document.createElement('canvas');
      fakeCamera.width = 480;
      fakeCamera.height = 270;
      const ctx = fakeCamera.getContext('2d');
      const samples = {};
      for (const kind of ['brake', 'all', 'tire']) {
        samples[kind] = await (await fetch('/api/sample?mode=' + kind)).blob();
      }
      const rear = await createImageBitmap(samples.brake);
      ctx.drawImage(rear, 0, 0, 480, 270);
      rear.close();
      const update = setInterval(() => ctx.fillRect(0, 0, 1, 1), 100);
      const getMedia = navigator.mediaDevices.getUserMedia;
      navigator.mediaDevices.getUserMedia = async () => fakeCamera.captureStream(10);
      try {
        byId('start-camera-report').click();
        await wait(() => !byId('report-take-photo').disabled, () => false, 'report camera start');
        byId('report-take-photo').click();
        await wait(() => byId('attached-results').children.length === 2, () => false, 'rear capture');
        for (const [kind,count] of [['all',4],['tire',5]]) {
          const uploader = byId('report-upload');
          const list = new DataTransfer();
          list.items.add(new File([samples[kind]], 'sample.jpg', {type:'image/jpeg'}));
          uploader.files = list.files;
          uploader.dispatchEvent(new Event('change'));
          await wait(() => byId('attached-results').children.length === count, () => false, kind + ' report capture');
        }
        if (preview.hidden || byId('document-results').tBodies[0].rows.length !== 5 ||
            !byId('print-report').disabled || byId('report-video').srcObject) throw Error('Automatic camera report failed.');
        form.elements.namedItem('plate').value = '12-12345';
        form.requestSubmit();
        if (byId('print-report').disabled) throw Error('Confirmed plate did not enable printing.');
      } finally {
        clearInterval(update);
        navigator.mediaDevices.getUserMedia = getMedia;
      }
    }
    report('Inspection stages and analysis modes OK');
  } catch (error) { report(error.message); }
})()
'@
            $demoEnabled = if ($Demo -and -not $SelfTest) { 'true' } else { 'false' }
            $null = $web.ExecuteScriptAsync("const demo = $demoEnabled;`n$sequence")
        })
    }
    $browser.Navigate($landing)
})
$form.add_Shown({ $null = $view.EnsureCoreWebView2Async($null) })
if ($SelfTest -or $Demo) {
    $timer = [Windows.Forms.Timer]::new()
    $timer.Interval = 145000
    $timer.add_Tick({ $timer.Stop(); $form.Close() })
    $timer.Start()
    if ($PreviewPath) {
        $previewTimer = [Windows.Forms.Timer]::new()
        $previewTimer.Interval = 100
        $previewTimer.add_Tick({
            if ($script:previewTask -and $script:previewTask.IsCompleted) {
                $previewTimer.Stop()
                try { $script:previewTask.GetAwaiter().GetResult() }
                catch { $script:failure = $_ }
                $form.Close()
            }
        })
        $previewTimer.Start()
    }
}
$null = $form.ShowDialog()
if ($script:previewStream) { $script:previewStream.Dispose() }
$form.Dispose()
if ($script:failure) { throw $script:failure }
if ($SelfTest) {
    if ($script:testResult -ne 'Inspection stages and analysis modes OK') {
        throw "Offline interface check failed: $script:testResult"
    }
    $script:testResult
} elseif ($Demo -and $script:testResult -and $script:testResult -ne 'Inspection stages and analysis modes OK') {
    throw "Offline demonstration failed: $script:testResult"
}
