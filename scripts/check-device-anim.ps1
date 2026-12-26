# ADR Studio check-device.bat startup animation helper.
# Draws the ASCII art scan, glides it to the top-left, then shows a loading
# animation until DoneFile appears (or MaxWaitMs elapses).
# Kept pure ASCII so it works regardless of the system code page / encoding.
param(
    [string]$DoneFile = '',
    [string]$ExitFile = '',
    [int]$MinLoadMs = 450,
    [int]$MaxWaitMs = 90000
)

$ErrorActionPreference = 'Stop'

$art = @(
    '     _      ____    ____            _                 _   _         ',
    '    / \    |  _ \  |  _ \     ___  | |_   _   _    __| | (_)   ___  ',
    '   / _ \   | | | | | |_) |   / __| | __| | | | |  / _` | | |  / _ \ ',
    '  / ___ \  | |_| | |  _ <    \__ \ | |_  | |_| | | (_| | | | | (_) |',
    ' /_/   \_\ |____/  |_| \_\   |___/  \__|  \__,_|  \__,_| |_|  \___/ ',
    '                                                                    '
)
$AW = 68
$AH = $art.Count
$oldFg = $null
$animated = $false

function Wait-Until([System.Diagnostics.Stopwatch]$watch, [double]$targetMs) {
    while ($watch.Elapsed.TotalMilliseconds -lt $targetMs) { }
}

function Write-StaticArt {
    for ($i = 0; $i -lt $AH; $i++) { [Console]::WriteLine($art[$i]) }
    [Console]::WriteLine('')
}

try {
    $canAnimate = $true
    if ([Console]::IsOutputRedirected) { $canAnimate = $false }
    $CW = 0
    $CH = 0
    if ($canAnimate) {
        $CW = [Console]::WindowWidth
        $CH = [Console]::WindowHeight
        if (($CW -lt ($AW + 4)) -or ($CH -lt ($AH + 4))) { $canAnimate = $false }
    }

    if (-not $canAnimate) {
        Write-StaticArt
    } else {
        $animated = $true
        $oldFg = [Console]::ForegroundColor
        [Console]::CursorVisible = $false
        [Console]::Clear()

        $cx = [int](($CW - $AW) / 2)
        if ($cx -lt 2) { $cx = 2 }
        if ($cx -gt ($CW - $AW - 1)) { $cx = $CW - $AW - 1 }
        $cy = [int](($CH - $AH) / 2) - 1
        if ($cy -lt 1) { $cy = 1 }

        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $next = 0.0

        # 1) Scan reveal: green scan column moves across, cyan art trails behind.
        $scanMs = 20.0
        for ($c = 0; $c -le $AW; $c++) {
            if ($c -lt $AW) {
                [Console]::ForegroundColor = 'Green'
                for ($r = 0; $r -lt $AH; $r++) {
                    [Console]::SetCursorPosition($cx + $c, $cy + $r)
                    [Console]::Write('|')
                }
            }
            if ($c -gt 0) {
                $prev = $c - 1
                [Console]::ForegroundColor = 'Cyan'
                for ($r = 0; $r -lt $AH; $r++) {
                    [Console]::SetCursorPosition($cx + $prev, $cy + $r)
                    [Console]::Write($art[$r].Substring($prev, 1))
                }
            }
            $next += $scanMs
            Wait-Until $sw $next
            if ($sw.Elapsed.TotalMilliseconds -gt ($next + $scanMs)) {
                $next = $sw.Elapsed.TotalMilliseconds
            }
        }

        # 2) Short settle, then glide to the top-left corner with eased motion.
        $next += 240.0
        Wait-Until $sw $next

        $frameMs = 16.0
        $frames = 26
        $fx = $cx
        $fy = $cy
        $tx = 2
        $ty = 1
        for ($t = 1; $t -le $frames; $t++) {
            $p = $t / $frames
            if ($p -lt 0.5) {
                $e = 4.0 * $p * $p * $p
            } else {
                $q = -2.0 * $p + 2.0
                $e = 1.0 - ($q * $q * $q) / 2.0
            }
            $nx = [int][Math]::Round($cx + ($tx - $cx) * $e)
            $ny = [int][Math]::Round($cy + ($ty - $cy) * $e)
            if (($nx -ne $fx) -or ($ny -ne $fy)) {
                $oldX1 = $fx + $AW - 1
                $newX1 = $nx + $AW - 1
                $newY1 = $ny + $AH - 1
                # Erase only the area vacated by the old frame (avoids flicker).
                for ($r = 0; $r -lt $AH; $r++) {
                    $oy = $fy + $r
                    if ($oy -le $newY1) {
                        $eStart = [Math]::Max($fx, $newX1 + 1)
                        if ($eStart -le $oldX1) {
                            [Console]::SetCursorPosition($eStart, $oy)
                            [Console]::Write((' ' * ($oldX1 - $eStart + 1)))
                        }
                    } else {
                        [Console]::SetCursorPosition($fx, $oy)
                        [Console]::Write((' ' * $AW))
                    }
                }
                [Console]::ForegroundColor = 'Cyan'
                for ($r = 0; $r -lt $AH; $r++) {
                    [Console]::SetCursorPosition($nx, $ny + $r)
                    [Console]::Write($art[$r])
                }
                $fx = $nx
                $fy = $ny
            }
            $next += $frameMs
            Wait-Until $sw $next
            if ($sw.Elapsed.TotalMilliseconds -gt ($next + $frameMs)) {
                $next = $sw.Elapsed.TotalMilliseconds
            }
        }

        # 3) Loading animation at top-left while device detection runs.
        $loadY = $ty + $AH + 1
        $lblText = ([char]0x52A0).ToString() + ([char]0x8F7D).ToString() + ([char]0x4E2D).ToString()
        $label = '[ ' + $lblText + ' ]'
        $spinX = $tx + 12
        $barX = $spinX + 2
        $barW = 24
        $blockW = 6
        $range = $barW - $blockW

        [Console]::ForegroundColor = 'Gray'
        [Console]::SetCursorPosition($tx, $loadY)
        [Console]::Write($label)

        $spinChars = '|', '/', '-', '\'
        $loadStart = $sw.Elapsed.TotalMilliseconds
        $next = $loadStart
        $loadFrame = 0
        $doneSeen = $false
        while ($true) {
            $elapsed = $sw.Elapsed.TotalMilliseconds - $loadStart
            if (-not $doneSeen) {
                if (($loadFrame % 3) -eq 0) {
                    if (($DoneFile -ne '') -and ([System.IO.File]::Exists($DoneFile))) { $doneSeen = $true }
                }
            }
            if ($doneSeen -and ($elapsed -ge $MinLoadMs)) { break }
            if (($MaxWaitMs -gt 0) -and ($elapsed -ge $MaxWaitMs)) { break }

            $spinChar = $spinChars[[int]($elapsed / 90.0) % 4]
            $u = ($elapsed % 1100.0) / 1100.0
            if ($u -lt 0.5) { $pp = $u * 2.0 } else { $pp = (1.0 - $u) * 2.0 }
            $pos = [int][Math]::Round($pp * $range)
            $bar = '[' + (' ' * $pos) + ('=' * $blockW) + (' ' * ($range - $pos)) + ']'

            [Console]::ForegroundColor = 'Green'
            [Console]::SetCursorPosition($spinX, $loadY)
            [Console]::Write([string]$spinChar)
            [Console]::ForegroundColor = 'Cyan'
            [Console]::SetCursorPosition($barX, $loadY)
            [Console]::Write($bar)

            $loadFrame++
            $next += 20.0
            Wait-Until $sw $next
            if ($sw.Elapsed.TotalMilliseconds -gt ($next + 60.0)) {
                $next = $sw.Elapsed.TotalMilliseconds
            }
        }

        # Clear the loading row and leave the cursor under the title for report output.
        try {
            $wipeW = [Console]::WindowWidth - 1
            if ($wipeW -lt 1) { $wipeW = 1 }
            [Console]::SetCursorPosition(0, $loadY)
            [Console]::Write((' ' * $wipeW))
        } catch { }
        [Console]::ForegroundColor = $oldFg
        [Console]::CursorVisible = $true
        [Console]::SetCursorPosition(0, $loadY)
        $animated = $false
    }
} catch {
    try {
        if ($oldFg -ne $null) { [Console]::ForegroundColor = $oldFg }
        if ($animated) {
            [Console]::Clear()
            [Console]::SetCursorPosition(0, 0)
            Write-StaticArt
        }
    } catch { }
} finally {
    if ($animated) {
        try { [Console]::ForegroundColor = $oldFg } catch { }
        try { [Console]::CursorVisible = $true } catch { }
    }
    if ($ExitFile -ne '') {
        try { [System.IO.File]::WriteAllText($ExitFile, 'ok') } catch { }
    }
}
