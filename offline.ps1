param([switch]$SelfTest)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms, System.Drawing

$form = [Windows.Forms.Form]::new()
$form.Text = 'محطة فحص الشتاء'
$form.ClientSize = [Drawing.Size]::new(700, 500)
$form.MinimumSize = [Drawing.Size]::new(715, 535)
$form.StartPosition = 'CenterScreen'
$form.Font = [Drawing.Font]::new('Segoe UI', 12)

$picker = [Windows.Forms.ComboBox]::new()
$picker.DropDownStyle = 'DropDownList'
$picker.RightToLeft = 'Yes'
$picker.SetBounds(460, 20, 220, 35)
$null = $picker.Items.AddRange(@('نقشة الإطار', 'طفاية الحريق', 'المثلث العاكس'))
$picker.SelectedIndex = 0
$modes = @('tire', 'extinguisher', 'triangle')

$upload = [Windows.Forms.Button]::new()
$upload.Text = 'اختيار صورة'
$upload.SetBounds(330, 20, 115, 35)
$example = [Windows.Forms.Button]::new()
$example.Text = 'تجربة عينة'
$example.SetBounds(205, 20, 115, 35)

$status = [Windows.Forms.Label]::new()
$status.SetBounds(20, 65, 660, 50)
$status.TextAlign = 'MiddleRight'
$status.RightToLeft = 'Yes'
$status.Text = 'اختر بند الفحص، ثم اختر صورة أو عينة تجريبية.'

$preview = [Windows.Forms.PictureBox]::new()
$preview.SizeMode = 'Zoom'
$preview.BackColor = [Drawing.Color]::WhiteSmoke
$preview.SetBounds(20, 120, 660, 360)
$preview.Anchor = 'Top, Bottom, Left, Right'
$form.Controls.AddRange(@($picker, $upload, $example, $status, $preview))

$labels = @{
    good = 'النقشة تبدو بحالة جيدة. نتيجة تجريبية.'
    bad = 'النقشة قد تكون متآكلة. افحصها مباشرة.'
    review = 'نتيجة الإطار تحتاج مراجعة.'
    extinguisher = 'تم رصد طفاية حريق.'
    extinguisher_review = 'ما تم رصد طفاية بوضوح في الصورة.'
    triangle = 'اقتراح تجريبي للمثلث. تحقّق يدويًا.'
    triangle_review = 'ما تم رصد المثلث العاكس بوضوح في الصورة.'
    equipment_review = 'تحقّق يدويًا من وجود الأداة.'
}

function Show-Inspection([string]$ImagePath) {
    try {
        $script:status.Text = 'جاري التحليل…'
        $script:form.Refresh()
        if ($script:preview.Image) { $script:preview.Image.Dispose(); $script:preview.Image = $null }
        $source = [Drawing.Image]::FromFile($ImagePath)
        try { $script:preview.Image = [Drawing.Bitmap]::new($source) }
        finally { $source.Dispose() }
        $resultJson = & pwsh -NoProfile -File (Join-Path $PSScriptRoot 'start.ps1') -Analyze $ImagePath -Mode $modes[$picker.SelectedIndex]
        if ($LASTEXITCODE -ne 0) { throw 'Prediction failed.' }
        $result = $resultJson | ConvertFrom-Json
        $script:status.Text = $labels[$result.label]
    } catch {
        $script:status.Text = 'تعذّر تحليل الصورة. جرّب ملف JPG أو PNG بحجم أقل من 8 ميغابايت.'
    }
}

$upload.Add_Click({
    $dialog = [Windows.Forms.OpenFileDialog]::new()
    $dialog.Filter = 'Images|*.jpg;*.jpeg;*.png;*.bmp;*.webp'
    try {
        if ($dialog.ShowDialog() -eq 'OK') { Show-Inspection $dialog.FileName }
    } finally { $dialog.Dispose() }
})
$example.Add_Click({
    $kind = $modes[$picker.SelectedIndex]
    Show-Inspection (Join-Path $PSScriptRoot "model/${kind}_sample.jpg")
})
if ($SelfTest) {
    for ($i = 0; $i -lt $modes.Length; $i++) {
        $picker.SelectedIndex = $i
        $kind = $modes[$i]
        Show-Inspection (Join-Path $PSScriptRoot "model/${kind}_sample.jpg")
        if ($status.Text -notin $labels.Values) { throw "Offline analysis failed for $kind." }
        Write-Output "$kind OK"
    }
} else {
    $null = $form.ShowDialog()
}
if ($preview.Image) { $preview.Image.Dispose() }
$form.Dispose()
