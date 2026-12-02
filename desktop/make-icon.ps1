# Rasterize the same three cube faces and rounded violet tile as frontend/public/glassbox.svg.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$sizes = 16, 24, 32, 48, 64, 128, 256
$images = [Collections.Generic.List[byte[]]]::new()
foreach ($size in $sizes) {
    $bitmap = [Drawing.Bitmap]::new($size, $size)
    $graphics = [Drawing.Graphics]::FromImage($bitmap)
    $graphics.SmoothingMode = [Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $graphics.ScaleTransform($size / 48.0, $size / 48.0)
    $tile = [Drawing.Drawing2D.GraphicsPath]::new()
    $tile.AddArc(1, 1, 26, 26, 180, 90)
    $tile.AddArc(21, 1, 26, 26, 270, 90)
    $tile.AddArc(21, 21, 26, 26, 0, 90)
    $tile.AddArc(1, 21, 26, 26, 90, 90)
    $tile.CloseFigure()
    $gradient = [Drawing.Drawing2D.LinearGradientBrush]::new(
        [Drawing.Point]::new(3,2), [Drawing.Point]::new(42,47),
        [Drawing.ColorTranslator]::FromHtml('#a89bf1'), [Drawing.ColorTranslator]::FromHtml('#38307b'))
    $blend = [Drawing.Drawing2D.ColorBlend]::new(3)
    $blend.Colors = @(('#a89bf1','#6350c5','#38307b') | ForEach-Object { [Drawing.ColorTranslator]::FromHtml($_) })
    $blend.Positions = [single[]]@(0, .5, 1)
    $gradient.InterpolationColors = $blend
    $graphics.FillPath($gradient, $tile)
    $top = [Drawing.PointF]::new(24,9)
    $left = [Drawing.PointF]::new(11,16.5)
    $right = [Drawing.PointF]::new(37,16.5)
    $middle = [Drawing.PointF]::new(24,24)
    $bottom = [Drawing.PointF]::new(24,39)
    $lowLeft = [Drawing.PointF]::new(11,31.5)
    $lowRight = [Drawing.PointF]::new(37,31.5)
    $faces = @(@($top,$right,$middle,$left), @($left,$middle,$bottom,$lowLeft), @($middle,$right,$lowRight,$bottom))
    $colors = @([Drawing.Color]::FromArgb(122,235,231,255), [Drawing.Color]::FromArgb(46,229,222,255), [Drawing.Color]::FromArgb(89,48,36,115))
    $pen = [Drawing.Pen]::new([Drawing.Color]::White, 1.8)
    $pen.LineJoin = [Drawing.Drawing2D.LineJoin]::Round
    for ($i=0; $i -lt 3; $i++) {
        $brush = [Drawing.SolidBrush]::new($colors[$i])
        $graphics.FillPolygon($brush, [Drawing.PointF[]]$faces[$i])
        $graphics.DrawPolygon($pen, [Drawing.PointF[]]$faces[$i])
        $brush.Dispose()
    }
    $stream = [IO.MemoryStream]::new()
    $bitmap.Save($stream, [Drawing.Imaging.ImageFormat]::Png)
    $images.Add($stream.ToArray())
    $pen.Dispose(); $tile.Dispose(); $gradient.Dispose()
    $stream.Dispose(); $graphics.Dispose(); $bitmap.Dispose()
}
$file = [IO.File]::Create((Join-Path $PSScriptRoot 'GlassBoxAI.ico'))
$writer = [IO.BinaryWriter]::new($file)
try {
    $writer.Write([uint16]0); $writer.Write([uint16]1); $writer.Write([uint16]$sizes.Length)
    $offset = 6 + 16 * $sizes.Length
    for ($i=0; $i -lt $sizes.Length; $i++) {
        $w = $sizes[$i] % 256
        $writer.Write([byte]$w); $writer.Write([byte]$w); $writer.Write([uint16]0)
        $writer.Write([uint16]1); $writer.Write([uint16]32)
        $writer.Write([uint32]$images[$i].Length); $writer.Write([uint32]$offset)
        $offset += $images[$i].Length
    }
    foreach ($image in $images) { $writer.Write($image) }
} finally { $writer.Dispose() }
