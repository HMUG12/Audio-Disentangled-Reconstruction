# Batch 44: build the ADR Studio installer (Inno Setup).
# NSIS (tauri bundle) hit the hard ~2GB data limit on our 3.89GB runtime,
# so the installer is produced by Inno Setup from the no-bundle output.
#
# 单一交付路径: Tauri 只负责产出 adr-desktop.exe (tauri.conf bundle.active=false,
# 本脚本再显式传 --no-bundle); 安装包唯一来源 = Inno Setup (installer.iss)。
#
# M4-b (1.3.2 起): 唯一发布包 = 基础版 (CPU 推理 + CPU 训练依赖, runtime-cpu)。
# GPU 加速改为软件内积木 (gpu-cu130 / gpu-cu126, 由 build_runtime.ps1 -AllowCuda
# 顺带产出 .adrcomp 离线包), 不再发布 GPU 整包; 旧 GPU 整包升级由安装器登记复用。
# -Gpu / -LegacyGpu 仅保留为旧三包回退分支 (open/architecture/v1.3.2-plan.md §7)。
#
# Usage (from repo root):
#   powershell -File scripts\build_installer.ps1              # 唯一基础包 (默认)
#   powershell -File scripts\build_installer.ps1 -Preview     # 预览版 (当前即 1.3.2-Preview)
#   powershell -File scripts\build_installer.ps1 -DryRun      # 只跑门禁 + 前置预检 (批次70)
#   powershell -File scripts\build_installer.ps1 -Gpu         # [回退分支] GPU 整包 (cu130)
#   powershell -File scripts\build_installer.ps1 -LegacyGpu   # [回退分支] GPU 旧卡整包 (cu126)
# Output:
#   desktop\src-tauri\target\release\bundle\inno\
#     ADR-Studio-<ver>-x64-setup.exe            (唯一基础包; 另两块仅回退分支)
param(
    # 打 GPU 包: 文件名加 -gpu 后缀 + 体检按 --allow-cuda 放行 nvidia_* 库
    [switch]$Gpu,
    # 打 GPU 旧卡包 (cu126): 面向 Pascal/Volta/Maxwell; 与 -Gpu 互斥
    [switch]$LegacyGpu,
    # 批次70 (Q2): 干跑 — 只验版本/合规门禁与前置 (ISCC / tauri CLI / runtime),
    # 不编译不签名; 门禁必须过 (硬失败), 前置缺失仅 WARN。成功结尾输出 DRY RUN OK。
    [switch]$DryRun,
    # 仅允许与 -DryRun 同用: 跳过耗时的 runtime 全量体检 (测试里只验门禁/不编译时使用;
    # 真打包永远执行 check_runtime, 不能被跳过)
    [switch]$SkipRuntimeCheck,
    # 当前为预览通道: 默认（或显式 -Preview）打 <base>-Preview（如 1.3.2-Preview）;
    # 只有明确宣布正式版时才传 -Official 去掉预览后缀。
    [switch]$Preview,
    [switch]$Official,
    # [兼容旧流程] 显式指定测试构建号 (如 -Beta 100 → 1.3.2-beta.100)
    [int]$Beta = 0
)
$ErrorActionPreference = "Stop"
if ($Gpu -and $LegacyGpu) {
  throw "-Gpu 与 -LegacyGpu 不能同时使用: 二选一 (cu130 新卡 / cu126 旧卡)"
}
$modeCount = 0
if ($Preview) { $modeCount++ }
if ($Official) { $modeCount++ }
if ($Beta -gt 0) { $modeCount++ }
if ($modeCount -gt 1) {
  throw "-Preview / -Official / -Beta 互斥, 只能选一个"
}
$isGpu = $Gpu -or $LegacyGpu

# PS 5.1: Stop 会把原生命令往 stderr 写的任何一行 (tauri CLI 的 "Info ..."、
# ISCC 的告警) 升级成终止性 NativeCommandError, 打包当场断掉 (批次120 同源
# 问题, 见 build_runtime.ps1)。原生命令成败只看 $LASTEXITCODE, 故用这两个
# 函数夹住; 必须在脚本顶层用 $script: 赋值, 写进函数只影响函数自身作用域。
function Enter-NativeStep {
    $script:EapSaved = $ErrorActionPreference
    $script:ErrorActionPreference = "Continue"
}
function Exit-NativeStep {
    $script:ErrorActionPreference = $script:EapSaved
}

$root = Split-Path -Parent $PSScriptRoot
$iscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) {
  if ($DryRun) { Write-Warning "DryRun: Inno Setup 6 not found at $iscc - 真打包会失败" }
  else { throw "Inno Setup 6 not found at: $iscc" }
}

# 打包前 runtime 体检 (批次 49b 固化规则, 防垃圾权重/个人数据面/底模混入)
$rtDirName = if ($LegacyGpu) { "runtime-gpu-cu126" }
             elseif ($Gpu) { "runtime-gpu" }
             else { "runtime-cpu" }
$rtRoot = Join-Path $root "build\$rtDirName"
$rtPy = Join-Path $root "build\$rtDirName\python\python.exe"
if (Test-Path $rtPy) { $py = $rtPy } else { $py = "python" }
if ((-not (Test-Path $rtPy)) -and $DryRun) {
  Write-Warning "DryRun: $rtDirName runtime python not found - 门禁用系统 python ($py)"
}

# 版本面 (2026-12): 默认预览版 <base>-Preview (当前即 1.3.2-Preview),
# -Official 回退正式版号, -Beta N 仅兼容旧测试包。必须在 check_versions 之前跑。
$stampArgs = @((Join-Path $PSScriptRoot "stamp_beta_version.py"))
if ($Official) { $stampArgs += "--official" }
elseif ($Beta -gt 0) { $stampArgs += @("--beta", "$Beta") }
else { $stampArgs += "--preview" }
# 干跑只报告、不落盘: 否则 -DryRun 会把版本面改成 git 提交数, 悄悄冲掉
# 显式构建号 (如 1.3.2-beta.100 → beta.85)。
if ($DryRun) { $stampArgs += "--dry-run" }
Write-Host "[build_installer] stamp: $py $stampArgs" -ForegroundColor Cyan
Enter-NativeStep
& $py @stampArgs
$stampRc = $LASTEXITCODE
Exit-NativeStep
if ($stampRc -ne 0) { throw "stamp_beta_version failed - 版本面未统一" }

# 批次69 (Q2): 版本面单源 + 合规门禁前置 — 漂移/缺口在出包前失败, 不产出坏包
foreach ($gate in @("check_versions.py", "check_compliance.py")) {
  Write-Host "[build_installer] gate: $gate" -ForegroundColor Cyan
  & $py (Join-Path $PSScriptRoot $gate)
  if ($LASTEXITCODE -ne 0) { throw "$gate failed - 修复后再打包" }
}

# 复审 #5: 打包门禁必须包含测试 (此前无 pytest, 坏提交可直接出安装包)
# 注意: runtime python 是分发运行时装, 不含 pytest; 单测必须用开发机 python。
if (-not $DryRun) {
  $devPy = $null
  $pyCmd = Get-Command python -ErrorAction SilentlyContinue
  if ($pyCmd) { $devPy = $pyCmd.Source }
  if (-not $devPy) { throw "pytest 门禁需要开发机 python (PATH 中未找到 python)" }
  & $devPy -m pytest --version 2>&1 | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "$devPy 未安装 pytest, 无法执行打包门禁" }
  Write-Host "[build_installer] gate: pytest (全量, $devPy)" -ForegroundColor Cyan
  # Windows 默认 temp 目录可能 PermissionError, 固定落到 build\_pytest_tmp;
  # numba 默认用户缓存目录在受限环境会 PermissionError 无限重试, 固定到仓库 build 下
  $pytestTmp = Join-Path $root "build\_pytest_tmp"
  $numbaCache = Join-Path $root "build\_numba_cache"
  New-Item -ItemType Directory -Force -Path $numbaCache | Out-Null
  $oldNumbaCache = $env:NUMBA_CACHE_DIR
  $env:NUMBA_CACHE_DIR = $numbaCache
  Push-Location $root
  try {
    & $devPy -m pytest -q --basetemp="$pytestTmp"
    $rcPytest = $LASTEXITCODE
  } finally {
    Pop-Location
    $env:NUMBA_CACHE_DIR = $oldNumbaCache
  }
  if ($rcPytest -ne 0) { throw "pytest failed - 修复后再打包" }
} else {
  Write-Warning "DryRun: 跳过 pytest 门禁 (真打包会先跑全量单测)"
}

# 打包脚本原先只消费现有 runtime, 不同步仓库源码 → runtime 陈旧时旧代码原样进
# 安装包 (1.3.2 三包曾整体漏掉最新修复)。这里按 build_runtime.ps1 Step5 同一
# 口径刷新自有源码树/文档白名单/GSV 源码, 依赖与权重保持不动。
if (-not $DryRun) {
  $rtAbs = (Resolve-Path $rtRoot).Path
  Write-Host "[build_installer] sync sources -> $rtDirName" -ForegroundColor Cyan
  foreach ($tree in @("adr", "configs", "scripts")) {
    robocopy (Join-Path $root $tree) (Join-Path $rtAbs $tree) /MIR /NFL /NDL /NJH /NJS /NP /XD __pycache__ /XF *.pyc | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "sync $tree failed ($LASTEXITCODE)" }
  }
  $docFiles = @(
    "quickstart.md", "guide.md", "troubleshooting.md", "tts-api-spec.md",
    "neko.md", "device-requirements.md", "settings-tutorial.md",
    "en\quickstart.md", "en\guide.md", "en\troubleshooting.md",
    "en\tts-api-spec.md", "en\neko.md", "en\device-requirements.md",
    "en\settings-tutorial.md"
  )
  $docsDst = Join-Path $rtAbs "docs"
  if (Test-Path $docsDst) { Remove-Item -Recurse -Force $docsDst }
  foreach ($rel in $docFiles) {
    $src = Join-Path (Join-Path $root "docs") $rel
    if (-not (Test-Path $src)) { throw "doc missing: docs/$rel" }
    $dst = Join-Path $docsDst $rel
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item $src $dst -Force
  }
  Copy-Item (Join-Path $root "README.md") (Join-Path $rtAbs "README.md") -Force
  $gsvSrc = Join-Path $root "third_party\gpt_sovits"
  $gsvDst = Join-Path $rtAbs "third_party\gpt_sovits"
  robocopy $gsvSrc $gsvDst /E /NFL /NDL /NJH /NJS /NP `
    /XD __pycache__ .git .github Docker docs logs output TEMP pretrained_models G2PWModel `
        GPT_weights GPT_weights_v2 GPT_weights_v3 GPT_weightsSoVITS SoVITS_weights SoVITS_weights_v2 SoVITS_weights_v3 `
        (Join-Path $gsvSrc "tools\asr\models") `
    /XF *.pyc G2PWModel_1.1.zip | Out-Null
  if ($LASTEXITCODE -ge 8) { throw "sync gpt_sovits failed ($LASTEXITCODE)" }
  # 同步后清一次自有代码树字节码 (check_runtime 第 13 项要求零残留)
  foreach ($tree in @("adr", "scripts", "third_party")) {
    $t = Join-Path $rtAbs $tree
    if (Test-Path $t) {
      Get-ChildItem $t -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
      Get-ChildItem $t -Recurse -File -Filter "*.pyc" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
    }
  }
}

if ($SkipRuntimeCheck -and (-not $DryRun)) {
  throw "-SkipRuntimeCheck 只能与 -DryRun 同用: 真打包必须执行 runtime 体检"
}
if ($SkipRuntimeCheck) {
  Write-Warning "DryRun: -SkipRuntimeCheck 已指定, 跳过 runtime 体检 (真打包会执行)"
} else {
  $checkArgs = @((Join-Path $PSScriptRoot "check_runtime.py"),
                 "--runtime", (Join-Path $root "build\$rtDirName"))
  if ($isGpu) { $checkArgs += "--allow-cuda" }
  Write-Host "[build_installer] runtime check: $py $checkArgs" -ForegroundColor Cyan
  & $py @checkArgs
  if ($LASTEXITCODE -ne 0) {
    if ($DryRun) { Write-Warning "DryRun: check_runtime 未通过 - 真打包会失败" }
    else { throw "check_runtime failed - 修复 runtime 后再打包" }
  }
}

# 批次69 (Q1): 固定版本 Tauri CLI (desktop/package.json 钉死), 不再 npx @2 动态解析
$tauriCli = Join-Path $root "desktop\node_modules\.bin\tauri.cmd"
if (-not (Test-Path $tauriCli)) {
  if ($DryRun) { Write-Warning "DryRun: tauri CLI missing - 真打包前需 cd desktop; npm ci" }
  else { throw "tauri CLI missing - 先执行: cd desktop && npm ci (版本见 package.json)" }
}

# 批次71 (复盘§二缺陷2): MAX_PATH 预检 — ISCC 编译期 (源侧) 与安装机写盘
# (装机侧) 均受 260 字符限制, 相对路径时代实测 12 个文件超限 (最长 269)。
# 阈值 250 (留 10 字符余量: 装机侧用户名长度不可控), 超限即拦并给中文报错。
if (Test-Path $rtRoot) {
  $rtAbs = (Resolve-Path $rtRoot).Path
  # 装机侧前缀近似 (per-user 安装): 构建机用户名近似装机机用户名
  $dstPrefix = Join-Path $env:LOCALAPPDATA "Programs\ADR Studio\runtime"
  $tooLong = New-Object System.Collections.Generic.List[string]
  try {
    Get-ChildItem $rtAbs -Recurse -File | ForEach-Object {
      $rel = $_.FullName.Substring($rtAbs.Length)
      if ($_.FullName.Length -gt 250) {
        $tooLong.Add(("源侧 {0}: {1}" -f $_.FullName.Length, $_.FullName))
      } elseif (($dstPrefix + $rel).Length -gt 250) {
        $tooLong.Add(("装机侧 {0}: {1}" -f ($dstPrefix + $rel).Length, $rel))
      }
    }
  } catch {
    throw "MAX_PATH 预检: runtime 内存在超出 260 字符的路径, 枚举即失败 ($($_.Exception.Message)) — 清理超长文件或缩短构建根后重试"
  }
  if ($tooLong.Count -gt 0) {
    $tooLong | Select-Object -First 5 | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    throw ("MAX_PATH 预检: {0} 个文件路径 >250 字符 (最多列 5 个, 阈值 250/上限 260) — 修复后再打包" -f $tooLong.Count)
  }
  Write-Host "[build_installer] MAX_PATH 预检通过 (源侧+装机侧, 阈值 250)" -ForegroundColor Green
} elseif ($DryRun) {
  Write-Warning "DryRun: build\$rtDirName 不存在 - 跳过 MAX_PATH 预检"
}

if ($DryRun) {
  Write-Output "DRY RUN OK"
  exit 0
}

Push-Location (Join-Path $root "desktop\src-tauri")
Enter-NativeStep
try {
  $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
  & $tauriCli build --no-bundle
  $rcTauri = $LASTEXITCODE
}
finally { Pop-Location }
Exit-NativeStep
if ($rcTauri -ne 0) { throw "tauri build failed" }

$isccArgs = @()
if ($LegacyGpu) {
  $isccArgs += "/DGPU_BUILD", "/DLEGACY_GPU_BUILD",
               "/DRUNTIME_DIR_NAME=runtime-gpu-cu126"
} elseif ($Gpu) {
  $isccArgs += "/DGPU_BUILD", "/DRUNTIME_DIR_NAME=runtime-gpu"
}
# 批次71 (复盘§二缺陷2): 绝对路径传 ISCC — 相对路径在 ISCC 侧不归一化,
# 构建根较深时实测 12 个文件超 MAX_PATH 260 (最长 269)。配合上面的预检块。
$isccArgs += "/DRUNTIME_DIR_ABS=" + (Resolve-Path $rtRoot).Path
$isccArgs += (Join-Path $PSScriptRoot "installer\installer.iss")
Enter-NativeStep
& $iscc @isccArgs
$rcIscc = $LASTEXITCODE
Exit-NativeStep
if ($rcIscc -ne 0) { throw "ISCC failed" }

$out = Join-Path $root "desktop\src-tauri\target\release\bundle\inno"
Get-ChildItem $out | Select-Object Name, @{n = 'MB'; e = { [math]::Round($_.Length / 1MB, 1) } }
Write-Output "Installer build OK"
