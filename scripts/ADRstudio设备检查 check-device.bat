@echo off
chcp 936 >nul
setlocal EnableExtensions EnableDelayedExpansion
title ADR Studio 设备要求检测

rem ============================================================
rem  ADR Studio 设备要求 / 安装包推荐 检测脚本
rem  用法: 双击运行, 或 check-device.bat --no-pause 跳过结尾暂停
rem ============================================================

rem ---- 启动/加载动画: 由同目录 check-device-anim.ps1 在后台绘制，检测同时进行 ----
set "UI_RUN="
set "UI_DONE=%TEMP%\adr_cd_ui_done_%RANDOM%_%RANDOM%.tmp"
set "UI_EXIT=%TEMP%\adr_cd_ui_exit_%RANDOM%_%RANDOM%.tmp"
del /q "!UI_DONE!" "!UI_EXIT!" 2>nul
if exist "%~dp0check-device-anim.ps1" (
  start "" /b powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0check-device-anim.ps1" -DoneFile "!UI_DONE!" -ExitFile "!UI_EXIT!"
  set "UI_RUN=1"
)

set "NEED_CU126=560076"
set "NEED_CU130=580000"
set "OLD_CARD=0"
set "IS_BLACKWELL=0"
set "GPU_FOUND=0"
set "GPU_CNT=0"
set "ARCH=未识别"
set "PREC=未知"
set "GPU_CC="
set "CC_MAJ="
set "CC_MIN=0"
set "SMI_CUDA=?"
set "SMI_MISSING=0"
set "SYSDRIVE=%SystemDrive%"
set "PAUSE_FLAG=1"
if /i "%~1"=="--no-pause" set "PAUSE_FLAG=0"

rem ---- 版本号: 在仓库内运行时读 adr\__init__.py, 否则用占位 ----
set "VER_TAG=版本号"
set "ROOT=%~dp0.."
if exist "%ROOT%\adr\__init__.py" for /f "tokens=2 delims== " %%v in ('findstr /b /c:"__version__" "%ROOT%\adr\__init__.py"') do set "VER_TAG=%%~v"
if "!VER_TAG!"=="" set "VER_TAG=版本号"

rem ---- 系统信息: 一次 PowerShell 查询, 失败则各行显示未知 ----
set "SYS_OSCAP="
set "SYS_OSVER="
set "SYS_OSBUILD=0"
set "SYS_OSARCH="
set "SYS_RAMGB="
set "SYS_RAMFREE="
set "SYS_CPUN="
set "SYS_CPUCORES="
set "SYS_CPULOG="
set "SYS_DISKFREE="
set "SYS_DISKTOT="
set "SYS_VIDEOS="
set "PSQ=$os=Get-CimInstance Win32_OperatingSystem;$cs=Get-CimInstance Win32_ComputerSystem;$cpu=(Get-CimInstance Win32_Processor)[0];$d=Get-PSDrive -Name ($env:SystemDrive.Substring(0,1));$v=(Get-CimInstance Win32_VideoController).Name -join [char]59;Write-Output ('OSCAP='+$os.Caption);Write-Output ('OSVER='+$os.Version);Write-Output ('OSBUILD='+$os.BuildNumber);Write-Output ('OSARCH='+$os.OSArchitecture);Write-Output ('RAMGB='+[math]::Round($cs.TotalPhysicalMemory/1GB,1));Write-Output ('RAMFREE='+[math]::Round($os.FreePhysicalMemory/1MB,1));Write-Output ('CPUN='+$cpu.Name.Trim());Write-Output ('CPUCORES='+$cpu.NumberOfCores);Write-Output ('CPULOG='+$cpu.NumberOfLogicalProcessors);Write-Output ('DISKFREE='+[math]::Round($d.Free/1GB,1));Write-Output ('DISKTOT='+[math]::Round(($d.Used+$d.Free)/1GB,1));Write-Output ('VIDEOS='+$v)"
for /f "usebackq tokens=1* delims==" %%a in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "%PSQ%" 2^>nul`) do set "SYS_%%a=%%b"
set /a OSB=%SYS_OSBUILD% 2>nul
if not defined OSB set "OSB=0"

rem ============================================================
rem  1) 探测 NVIDIA 显卡 / 驱动 / 显存 / 算力
rem ============================================================
set "GPU_NAME="
set "DRIVER="
set "VRAM_MB="
set "D_MAJ=0"
set "D_MIN=0"
set "D_NUM=0"
set "VRAM10=0"
set "VRAM_GB_STR="
set "SM_TAG="

where nvidia-smi >nul 2>nul
if errorlevel 1 set "SMI_MISSING=1"
if "!SMI_MISSING!"=="1" goto :gpu_probe_done

for /f "tokens=1,2,3,4,5 delims=," %%a in ('nvidia-smi --query-gpu^=index^,name^,driver_version^,memory.total^,compute_cap --format^=csv^,noheader^,nounits 2^>nul') do (
  set /a GPU_CNT+=1
  if "!GPU_FOUND!"=="0" (
    set "GPU_FOUND=1"
    set "GPU_IDX=%%a"
    set "GPU_NAME=%%b"
    set "DRIVER=%%c"
    set "VRAM_MB=%%d"
    set "GPU_CC=%%e"
  )
)
rem 老驱动 nvidia-smi 可能不支持 compute_cap 字段, 退回 4 字段查询
if "!GPU_FOUND!"=="0" (
  for /f "tokens=1,2,3,4 delims=," %%a in ('nvidia-smi --query-gpu^=index^,name^,driver_version^,memory.total --format^=csv^,noheader^,nounits 2^>nul') do (
    set /a GPU_CNT+=1
    if "!GPU_FOUND!"=="0" (
      set "GPU_FOUND=1"
      set "GPU_IDX=%%a"
      set "GPU_NAME=%%b"
      set "DRIVER=%%c"
      set "VRAM_MB=%%d"
    )
  )
)
if "!GPU_FOUND!"=="0" goto :gpu_probe_done

rem 去掉 CSV 字段前的空格
for /f "tokens=*" %%x in ("!GPU_NAME!") do set "GPU_NAME=%%x"
for /f "tokens=*" %%x in ("!DRIVER!") do set "DRIVER=%%x"
for /f "tokens=*" %%x in ("!VRAM_MB!") do set "VRAM_MB=%%x"
for /f "tokens=*" %%x in ("!GPU_CC!") do set "GPU_CC=%%x"

rem 驱动头部给出的最高支持 CUDA 版本
for /f "tokens=9" %%a in ('nvidia-smi 2^>nul ^| findstr /c:"CUDA Version"') do set "SMI_CUDA=%%a"

rem 驱动版本 -> 数字 (560.76 -> 560076, 580 -> 580000)
for /f "tokens=1,2 delims=." %%a in ("!DRIVER!") do (
  set "D_MAJ=%%a"
  set "D_MIN=%%b"
)
if not defined D_MIN set "D_MIN=0"
set "D_MAJ_S="
for /f "tokens=* delims=0" %%x in ("!D_MAJ!") do set "D_MAJ_S=%%x"
if not defined D_MAJ_S set "D_MAJ_S=0"
set "D_MIN_S="
for /f "tokens=* delims=0" %%x in ("!D_MIN!") do set "D_MIN_S=%%x"
if not defined D_MIN_S set "D_MIN_S=0"
set /a D_NUM=D_MAJ_S*1000+D_MIN_S 2>nul
if not defined D_NUM set "D_NUM=0"

rem 显存 MB -> GB(一位小数) / 训练档位判定用
echo !VRAM_MB!| findstr /r "^[0-9][0-9]*$" >nul
if not errorlevel 1 set /a VRAM10=(VRAM_MB*10)/1024
if %VRAM10% GTR 0 set "VRAM_GB_STR=!VRAM10:~0,-1!.!VRAM10:~-1!"

rem 算力 -> 架构 / 是否老卡 / 是否需要 cu130
if "!GPU_FOUND!"=="1" call :map_arch
if defined GPU_CC set "SM_TAG=!GPU_CC:.=!"
:gpu_probe_done

rem ============================================================
rem  2) 检测本机已安装的 ADR Studio 包型
rem ============================================================
set "INST_DIR="
set "INST_VAR="
if exist "%LOCALAPPDATA%\Programs\ADR Studio\runtime\BUILD_VARIANT.txt" set "INST_DIR=%LOCALAPPDATA%\Programs\ADR Studio"
if not defined INST_DIR if exist "%ProgramFiles%\ADR Studio\runtime\BUILD_VARIANT.txt" set "INST_DIR=%ProgramFiles%\ADR Studio"
if defined INST_DIR for /f "usebackq tokens=*" %%v in ("!INST_DIR!\runtime\BUILD_VARIANT.txt") do set "INST_VAR=%%v"

rem ============================================================
rem  3) 决策: 推荐安装包 (REC_TAG: cpu / gpu / gpu-cu126)
rem ============================================================
set "PKG_CPU=ADR-Studio-!VER_TAG!-x64-setup.exe"
set "PKG_GPU=ADR-Studio-!VER_TAG!-x64-gpu-setup.exe"
set "PKG_CU126=ADR-Studio-!VER_TAG!-x64-gpu-cu126-setup.exe"
set "REC_TAG=cpu"
set "REC_FILE=%PKG_CPU%"
set "REC_TITLE=CPU 版"
set "REC_WHY="
set "REC_DESC="
set "REC_ALT="

if "!GPU_FOUND!"=="0" goto :rec_nogpu
if !D_NUM! LSS %NEED_CU126% goto :rec_driver_old
if "!OLD_CARD!"=="1" goto :rec_cu126
if !D_NUM! GEQ %NEED_CU130% goto :rec_cu130
if "!IS_BLACKWELL!"=="1" goto :rec_blackwell_old
goto :rec_cu126_upgrade

:rec_nogpu
set "REC_TAG=cpu"
set "REC_FILE=%PKG_CPU%"
set "REC_TITLE=CPU 版 · CPU 推理 + 声纹门禁"
set "REC_ALT="
set "HAS_NV=0"
echo !SYS_VIDEOS!| findstr /i /c:"NVIDIA" >nul && set "HAS_NV=1"
if "!HAS_NV!"=="1" (
  set "REC_WHY=检测到 NVIDIA 显示适配器, 但 nvidia-smi 不可用, 驱动未装好或已损坏"
  set "REC_DESC=先安装或修复 NVIDIA 驱动并重启, 再运行本脚本复核; 驱动就绪后可改用 GPU 包"
) else (
  set "REC_WHY=未检测到 NVIDIA 显卡"
  set "REC_DESC=CPU 推理与声纹门禁可用; 需要训练请换用带 NVIDIA 显卡（≥ 4 GB 显存）的机器或云 GPU"
)
goto :prep

:rec_driver_old
set "REC_TAG=cpu"
set "REC_FILE=%PKG_CPU%"
set "REC_TITLE=CPU 版（临时）· 驱动过旧, GPU 暂不可用"
set "REC_WHY=显卡 !GPU_NAME!（!ARCH!）, 驱动 !DRIVER! 低于 cu126 门槛 560.76（最高支持 CUDA !SMI_CUDA!）"
if %OSB% LSS 10240 (
  set "REC_DESC=Windows 7/8 无法安装现代 NVIDIA 驱动, 只能长期使用 CPU 推理; 需要 GPU 训练请换机器"
  set "REC_ALT="
) else if "!OLD_CARD!"=="1" (
  set "REC_DESC=到 NVIDIA 官网把驱动升级到 R580 分支（580.xx, 满足 ≥ 560.76）后改用 GPU 旧卡版; 升级驱动无需重装本软件"
  set "REC_ALT=升级驱动后改用: %PKG_CU126%"
) else if "!IS_BLACKWELL!"=="1" (
  set "REC_DESC=到 NVIDIA 官网把驱动升级到 580 及以上后改用 GPU 版; 升级驱动前暂用 CPU 推理"
  set "REC_ALT=升级驱动后改用: %PKG_GPU%"
) else (
  set "REC_DESC=到 NVIDIA 官网把驱动升级到 580 及以上后改用 GPU 版; 升级驱动无需重装本软件"
  set "REC_ALT=升级驱动后改用: %PKG_GPU%"
)
goto :prep

:rec_cu126
set "REC_TAG=gpu-cu126"
set "REC_FILE=%PKG_CU126%"
set "REC_TITLE=GPU 旧卡版 · CUDA 12.6（cu126）"
set "REC_WHY=老架构 !ARCH!（!GPU_NAME!）, 驱动 !DRIVER! 满足 cu126 ≥ 560.76"
set "REC_DESC=面向 Maxwell / Pascal / Volta（GTX 10 系、MX150/250/350、P106/P104 等）, 训练 + GPU 推理可用"
set "REC_ALT="
goto :prep

:rec_cu130
set "REC_TAG=gpu"
set "REC_FILE=%PKG_GPU%"
set "REC_TITLE=GPU 版 · CUDA 13（cu130）"
set "REC_WHY=新架构 !ARCH!（!GPU_NAME!）, 驱动 !DRIVER! 满足 cu130 ≥ 580"
set "REC_DESC=训练 + GPU 推理全功能; 驱动与显卡均满足要求"
set "REC_ALT="
if %OSB% LSS 10240 set "REC_ALT=注意: Windows 7/8 不支持该驱动链, 建议改用 CPU 版 %PKG_CPU%"
goto :prep

:rec_cu126_upgrade
set "REC_TAG=gpu-cu126"
set "REC_FILE=%PKG_CU126%"
set "REC_TITLE=GPU 旧卡版 · CUDA 12.6（当前驱动下可用）"
set "REC_WHY=架构 !ARCH!（!GPU_NAME!）, 驱动 !DRIVER! 满足 cu126 ≥ 560.76, 但低于 cu130 ≥ 580"
set "REC_DESC=可先用 cu126 包驱动你的显卡; 建议升级 NVIDIA 驱动到 580+ 后改用 GPU 版"
set "REC_ALT=升级驱动后改用: %PKG_GPU%"
goto :prep

:rec_blackwell_old
set "REC_TAG=cpu"
set "REC_FILE=%PKG_CPU%"
set "REC_TITLE=CPU 版（等待驱动升级）"
set "REC_WHY=Blackwell 架构（!GPU_NAME!）不在 cu126 旧卡包支持范围, 且驱动 !DRIVER! 低于 cu130 ≥ 580"
set "REC_DESC=到 NVIDIA 官网把驱动升级到 580 及以上后改用 GPU 版; 升级驱动前暂用 CPU 推理"
set "REC_ALT=升级驱动后改用: %PKG_GPU%"
goto :prep

:prep
rem ============================================================
rem  4) 汇总各项状态与计数
rem ============================================================
set "OK_N=0"
set "WARN_N=0"
set "FAIL_N=0"
set "INFO_N=0"
call :to10 "!SYS_RAMGB!" RAM10
call :to10 "!SYS_RAMFREE!" RAMF10
call :to10 "!SYS_DISKFREE!" DF10
call :to10 "!SYS_DISKTOT!" DT10

rem 操作系统
set "OS_FLAG=ok"
set "OS_VAL=!SYS_OSCAP!（Build !SYS_OSBUILD!，!SYS_OSARCH!）"
if not defined SYS_OSCAP (
  set "OS_FLAG=warn"
  set "OS_VAL=未知（系统信息查询失败）"
) else (
  if "!SYS_OSARCH:64=!"=="!SYS_OSARCH!" (
    set "OS_FLAG=fail"
    set "OS_VAL=!SYS_OSCAP!（Build !SYS_OSBUILD!，!SYS_OSARCH!），需要 64 位 Windows"
  )
  if %OSB% LSS 10240 (
    set "OS_FLAG=warn"
    set "OS_VAL=!SYS_OSCAP!（Build !SYS_OSBUILD!，!SYS_OSARCH!），系统过旧，仅建议 CPU 推理"
  )
)
call :tally !OS_FLAG!

rem 处理器
if defined SYS_CPUN (
  set "CPU_FLAG=ok"
  set "CPU_VAL=!SYS_CPUN! · !SYS_CPUCORES! 核 / !SYS_CPULOG! 线程"
) else (
  set "CPU_FLAG=warn"
  set "CPU_VAL=无法读取 CPU 信息"
)
call :tally !CPU_FLAG!

rem 内存
if not defined SYS_RAMGB (
  set "RAM_FLAG=warn"
  set "RAM_VAL=无法读取内存信息（最低 8 GB，推荐 16 GB）"
) else if %RAM10% LSS 80 (
  set "RAM_FLAG=fail"
  set "RAM_VAL=!SYS_RAMGB! GB，可用 !SYS_RAMFREE! GB，低于最低 8 GB"
) else if %RAM10% LSS 160 (
  set "RAM_FLAG=warn"
  set "RAM_VAL=!SYS_RAMGB! GB，可用 !SYS_RAMFREE! GB，8 GB 可运行，推荐 16 GB"
) else (
  set "RAM_FLAG=ok"
  set "RAM_VAL=!SYS_RAMGB! GB，可用 !SYS_RAMFREE! GB（最低 8 GB，推荐 16 GB）"
)
call :tally !RAM_FLAG!

rem 磁盘
if not defined SYS_DISKFREE (
  set "DISK_FLAG=warn"
  set "DISK_VAL=无法读取磁盘空间（最低 10 GB，推荐 20 GB）"
) else if %DF10% LSS 100 (
  set "DISK_FLAG=fail"
  set "DISK_VAL=!SYSDRIVE! 可用 !SYS_DISKFREE! GB / 总计 !SYS_DISKTOT! GB，低于最低 10 GB"
) else if %DF10% LSS 200 (
  set "DISK_FLAG=warn"
  set "DISK_VAL=!SYSDRIVE! 可用 !SYS_DISKFREE! GB / 总计 !SYS_DISKTOT! GB，建议预留 20 GB"
) else (
  set "DISK_FLAG=ok"
  set "DISK_VAL=!SYSDRIVE! 可用 !SYS_DISKFREE! GB / 总计 !SYS_DISKTOT! GB（最低 10 GB，推荐 20 GB）"
)
call :tally !DISK_FLAG!

rem 显卡与驱动
set "ARCH_SHOW=0"
set "DRV_SHOW=0"
set "VRAM_SHOW=0"
set "ADP_SHOW=0"
set "CAP_SHOW=0"
if "!GPU_FOUND!"=="0" (
  set "GPU_FLAG=warn"
  if "!SMI_MISSING!"=="1" (
    set "GPU_VAL=未找到 nvidia-smi，未安装 NVIDIA 驱动或非 NVIDIA 显卡"
  ) else (
    set "GPU_VAL=nvidia-smi 无输出，未检测到可用的 NVIDIA GPU"
  )
  if defined SYS_VIDEOS (
    set "ADP_SHOW=1"
    set "ADP_VAL=!SYS_VIDEOS!"
  )
  set "CAP_SHOW=1"
  set "CAP_VAL=CPU 推理 + 声纹门禁（训练需要 NVIDIA GPU）"
) else (
  set "GPU_FLAG=ok"
  set "GPU_VAL=!GPU_NAME!"
  if !GPU_CNT! GTR 1 set "GPU_VAL=!GPU_NAME!，共 !GPU_CNT! 张 NVIDIA 显卡，按第 1 张判定"
  set "ARCH_SHOW=1"
  if defined GPU_CC (
    set "ARCH_VAL=!ARCH!（sm_!SM_TAG!），支持 !PREC!"
  ) else (
    set "ARCH_VAL=!ARCH!，支持 !PREC!"
  )
  set "DRV_SHOW=1"
  if !D_NUM! GEQ %NEED_CU130% (
    set "DRV_FLAG=ok"
    set "DRV_VAL=!DRIVER!，最高支持 CUDA !SMI_CUDA!，满足 cu130（≥ 580）"
  ) else if !D_NUM! GEQ %NEED_CU126% (
    if "!OLD_CARD!"=="1" (
      set "DRV_FLAG=ok"
      set "DRV_VAL=!DRIVER!，最高支持 CUDA !SMI_CUDA!，满足 cu126（≥ 560.76）"
    ) else (
      set "DRV_FLAG=warn"
      set "DRV_VAL=!DRIVER!，最高支持 CUDA !SMI_CUDA!，满足 cu126，但低于 cu130（≥ 580）"
    )
  ) else (
    set "DRV_FLAG=fail"
    set "DRV_VAL=!DRIVER!，最高支持 CUDA !SMI_CUDA!，过旧，低于 cu126（≥ 560.76）"
  )
  set "VRAM_SHOW=1"
  if not defined VRAM_GB_STR (
    set "VRAM_FLAG=warn"
    set "VRAM_VAL=无法读取显存容量"
  ) else if %VRAM10% LSS 40 (
    set "VRAM_FLAG=warn"
    set "VRAM_VAL=!VRAM_GB_STR! GB，低于 4 GB 训练下限，仅建议 GPU 推理"
  ) else if %VRAM10% LSS 80 (
    set "VRAM_FLAG=warn"
    set "VRAM_VAL=!VRAM_GB_STR! GB，低显存档（batch 1~2，单段 ≤ 10 秒）"
  ) else if %VRAM10% LSS 120 (
    set "VRAM_FLAG=ok"
    set "VRAM_VAL=!VRAM_GB_STR! GB，8 GB 档（batch 4）"
  ) else (
    set "VRAM_FLAG=ok"
    set "VRAM_VAL=!VRAM_GB_STR! GB，12 GB+ 档（batch 8，BF16）"
  )
)
call :tally !GPU_FLAG!
if "!ARCH_SHOW!"=="1" call :tally info
if "!DRV_SHOW!"=="1" call :tally !DRV_FLAG!
if "!VRAM_SHOW!"=="1" call :tally !VRAM_FLAG!
if "!ADP_SHOW!"=="1" call :tally info
if "!CAP_SHOW!"=="1" call :tally info

rem 已安装包型
set "INST_LABEL="
if "!INST_VAR!"=="cpu" set "INST_LABEL=CPU 版"
if "!INST_VAR!"=="gpu" set "INST_LABEL=GPU 版（cu130）"
if "!INST_VAR!"=="gpu-cu126" set "INST_LABEL=GPU 旧卡版（cu126）"
if defined INST_VAR if not defined INST_LABEL set "INST_LABEL=未知包型（!INST_VAR!）"
if not defined INST_VAR (
  set "INST_FLAG=info"
  set "INST_VAL=未检测到 ADR Studio，首次安装请使用推荐包"
) else if "!INST_VAR!"=="!REC_TAG!" (
  set "INST_FLAG=ok"
  set "INST_VAL=!INST_LABEL!，与推荐包一致，无需更换"
) else (
  set "INST_FLAG=warn"
  set "INST_VAL=!INST_LABEL!，与推荐包不同，可直接覆盖安装推荐包"
)
call :tally !INST_FLAG!

rem ============================================================
rem  5) 输出
rem ============================================================
set /a TOTAL_N=OK_N+WARN_N+FAIL_N+INFO_N

rem ---- 检测已完成: 通知后台动画收尾，等待其清理加载行后再输出 ----
if defined UI_RUN (
  type nul > "!UI_DONE!"
  for /l %%i in (1,1,40) do (
    if not exist "!UI_EXIT!" ping -n 1 -w 1 127.0.0.1 >nul
  )
  del /q "!UI_DONE!" "!UI_EXIT!" 2>nul
)

echo [ 检测结论 ]
echo.
echo   推荐安装包:  !REC_FILE!
echo   包型说明:    !REC_TITLE!
echo   判定依据:    !REC_WHY!
if defined REC_DESC echo   使用说明:    !REC_DESC!
if defined REC_ALT echo   后续建议:    !REC_ALT!
echo.
echo   检测结果:    通过 !OK_N! 项，提醒 !WARN_N! 项，失败 !FAIL_N! 项，提示 !INFO_N! 项（共 !TOTAL_N! 项）
if !FAIL_N! GTR 0 (
  echo   总结论:      存在失败项，请先按上方使用说明处理后再安装
) else if !WARN_N! GTR 0 (
  echo   总结论:      基本可用，请留意下方提醒项（驱动 / 显存 / 安装包型）
) else (
  echo   总结论:      全部通过，本机满足推荐安装包要求
)
echo.
echo [ 检测明细 ]
echo.
echo   状态    项目          检测结果
echo   ------  ------------  ------------------------------------------------
call :row "!OS_FLAG!" "操作系统    " "!OS_VAL!"
call :row "!CPU_FLAG!" "处理器      " "!CPU_VAL!"
call :row "!RAM_FLAG!" "内存        " "!RAM_VAL!"
call :row "!DISK_FLAG!" "磁盘        " "!DISK_VAL!"
call :row "!GPU_FLAG!" "显卡        " "!GPU_VAL!"
if "!ARCH_SHOW!"=="1" call :row "info" "显卡架构    " "!ARCH_VAL!"
if "!DRV_SHOW!"=="1" call :row "!DRV_FLAG!" "显卡驱动    " "!DRV_VAL!"
if "!VRAM_SHOW!"=="1" call :row "!VRAM_FLAG!" "显存        " "!VRAM_VAL!"
if "!ADP_SHOW!"=="1" call :row "info" "图形适配器  " "!ADP_VAL!"
if "!CAP_SHOW!"=="1" call :row "info" "可用能力    " "!CAP_VAL!"
call :row "!INST_FLAG!" "当前安装    " "!INST_VAL!"
echo.
echo ------------------------------------------------------------
echo   提示  1. 安装后可在软件内 "启动器左栏 / 维护 / 环境诊断" 复核本机状态
echo         2. 驱动门槛 cu126 ≥ 560.76，cu130 ≥ 580；老卡可用 R580 分支（580.xx）
echo         3. 升级 NVIDIA 驱动无需重装本软件；无法升级驱动时继续用 CPU 推理
echo ------------------------------------------------------------
goto :finish

rem ============================================================
rem  工具子程序
rem ============================================================
:tally
if "%~1"=="ok" set /a OK_N+=1
if "%~1"=="warn" set /a WARN_N+=1
if "%~1"=="fail" set /a FAIL_N+=1
if "%~1"=="info" set /a INFO_N+=1
exit /b

:row
set "RT=%~1"
set "TAG=[ OK ]"
if "%RT%"=="warn" set "TAG=[WARN]"
if "%RT%"=="fail" set "TAG=[FAIL]"
if "%RT%"=="info" set "TAG=[INFO]"
echo   !TAG!  %~2  %~3
exit /b

:to10
rem 小数转十分位整数 (63.6 -> 636), 用于批处理数值比较
set "_IN=%~1"
set "_O=0"
if not defined _IN goto :to10_done
for /f "tokens=1,2 delims=." %%a in ("!_IN!") do (
  set /a _O=%%a*10
  if not "%%b"=="" for /f "tokens=* delims=0" %%x in ("%%b") do set /a _O+=%%x
)
:to10_done
set "%2=%_O%"
exit /b

rem ============================================================
rem  算力 -> 架构判定 (与 adr/core/device.py GPU_ARCHS 保持一致)
rem ============================================================
:map_arch
set "ARCH=未识别"
set "PREC=未知"
set "OLD_CARD=0"
set "IS_BLACKWELL=0"
if not defined GPU_CC goto :ma_heur
set "CC_MAJ=0"
set "CC_MIN=0"
for /f "tokens=1,2 delims=." %%a in ("!GPU_CC!") do (
  set "CC_MAJ=%%a"
  set "CC_MIN=%%b"
)
if not defined CC_MIN set "CC_MIN=0"
if not defined CC_MAJ set "CC_MAJ=0"
if "!CC_MAJ!"=="5" goto :ma_maxwell
if "!CC_MAJ!"=="6" goto :ma_pascal
if "!CC_MAJ!"=="7" goto :ma_volta_turing
if "!CC_MAJ!"=="8" goto :ma_ampere
if "!CC_MAJ!"=="9" goto :ma_hopper
if !CC_MAJ! GEQ 10 goto :ma_blackwell
goto :ma_heur

:ma_maxwell
set "ARCH=Maxwell"
set "OLD_CARD=1"
set "PREC=FP32（无 FP16）"
exit /b

:ma_pascal
set "ARCH=Pascal"
if "!CC_MIN!"=="0" set "ARCH=Maxwell"
set "OLD_CARD=1"
set "PREC=FP16"
exit /b

:ma_volta_turing
if "!CC_MIN!"=="5" (
  set "ARCH=Turing"
  set "OLD_CARD=0"
  set "PREC=FP16"
  exit /b
)
set "ARCH=Volta"
set "OLD_CARD=1"
set "PREC=FP16"
exit /b

:ma_ampere
set "ARCH=Ampere"
if "!CC_MIN!"=="9" set "ARCH=Ada Lovelace"
set "OLD_CARD=0"
set "PREC=FP16 / BF16"
exit /b

:ma_hopper
set "ARCH=Hopper"
set "OLD_CARD=0"
set "PREC=FP16 / BF16"
exit /b

:ma_blackwell
set "ARCH=Blackwell"
set "OLD_CARD=0"
set "IS_BLACKWELL=1"
set "PREC=FP16 / BF16"
exit /b

:ma_heur
set "ARCH=未识别（按型号推断）"
set "HEUR=0"
echo !GPU_NAME!| findstr /i /c:"GTX 10" /c:"GTX 9" /c:"GTX 7" /c:"GT 10" /c:"GT 7" /c:"MX1" /c:"MX2" /c:"MX3" /c:"P106" /c:"P104" /c:"P102" /c:"P100" /c:"P40" /c:"P4 " /c:"P6 " /c:"V100" /c:"TITAN X" /c:"GTX TITAN" /c:"Quadro P" /c:"Quadro M" /c:"Tesla P" /c:"Tesla M" /c:"Tesla V" >nul
if !errorlevel!==0 (
  set "OLD_CARD=1"
  set "ARCH=Maxwell / Pascal / Volta（型号推断）"
  set "PREC=FP16"
) else (
  set "OLD_CARD=0"
  set "ARCH=Turing 或更新（型号推断）"
)
exit /b

:finish
echo.
if "%PAUSE_FLAG%"=="1" pause
endlocal
exit /b 0
rem ===ADR-SIG-V1-BEGIN===
rem ALG=SHA256-RSA-PKCS1
rem HASH=lil9szXiK1MyYwf23dDIFJxapVf/Yg7R0ITyyZLnybs=
rem SIG=NmVxNB3cHjrKQm/WztXdjOZelFCrN3F1Yaz3NmeHsK/IOjoyu5wdUkuH9Z8Qal6xm3v5A4TJb4Pu8c6xHhkGytsccgcjrZB27w9YBSm5CokrKfVNqf/JSuXgDiDud4j5ngiF6kHZ4xgKpuBeVua1iKIocLKM6c5lAV3QeNrYfDIs/8BJHn4tMoWjYPqgGIeEWkQU3fzWGpQUUjpWSJlG68YY1aJRNjSrG7de0z7ur5Pev5DjOJOJmlfdNydCDzSXFHCk2r3fB+ynq8ZQe0rU9dEBTOsGPFXwBVJ+n1hG/qDa4QM+HuOxx/yzlYN+KdNxbACTL/hfpLUjQj2C/2Jwh/ocrFaTcb6/UBF+0MklsJPOWHeTB3n87GrfzW2KGDKICjnTmj3TL9aA9jPCPsoNi7LDPxEpUBNOW2vif95mXqblacL+b11UGCP+dCwhGwk1QqvIAvDETgsfSxM4CjVLdwIHYIuuv689Ujzrr4hlAnb9ARnx3VjyVMv0sGPM0vD9
rem CERT.BEGIN
rem MIIEaDCCAtCgAwIBAgIQXqmYu+qtH7RKCQNlpQpYVTANBgkqhkiG9w0BAQsFADBMMQswCQYDVQQGEwJDTjEUMBIGA1UECwwL
rem T3BlbiBTb3VyY2UxFjAUBgNVBAoMDU9wZW5DbGFzcy1Cb3gxDzANBgNVBAMMBkhNVUcxMjAeFw0yNjA5MjYwNDU2MDNaFw0y
rem OTA5MjYwNTA2MDNaMEwxCzAJBgNVBAYTAkNOMRQwEgYDVQQLDAtPcGVuIFNvdXJjZTEWMBQGA1UECgwNT3BlbkNsYXNzLUJv
rem eDEPMA0GA1UEAwwGSE1VRzEyMIIBojANBgkqhkiG9w0BAQEFAAOCAY8AMIIBigKCAYEAz+4x0MWKY6IDOZNwr/Wt+VLRnld5
rem nNBbT+3N+X8wMbi43xJXt3wscK1XSUUUWDq8WAaPWouFZC98luOX1aB0FR0uAW6jmKBGNc/Cf5I+bGdoyX6bfKemOkH0vM+y
rem M5b+TVXlrePMQzPAt7SkGoLbLWAJUjmtiGyRnup/iAuYlNBPMB9X+XRi6ThxSo27TYcJQrH1DQ2dyehxINATg3S0/Pws4SeZ
rem 7QT80XCfOHu4u4l9OnOPqc5NN5+/U+/kIDPt4mPSWtG0pR2mT6GRq1SS3LmZ6FOKyA3SYVdCSQ/jaEWnPEwUrCV/tlk8X7Xj
rem wY9QKfREITCgBKBThz6IhZ8B6VwOqnt9/kL2fUQeIkwCyuKy6gdERMW7qQzAfP2THtBUgbclxV3q1JGZnbQenViVlxtL4akm
rem Pj1/BK/duFmcr2kopH1LGJxIn+pNcyShR0jpp2iW0HSu4TTYkVbANpxDvwgVQpWzYCw0EFqmQDOtQmhpdOegDhQRJdwfuRX5
rem 0flNAgMBAAGjRjBEMA4GA1UdDwEB/wQEAwIHgDATBgNVHSUEDDAKBggrBgEFBQcDAzAdBgNVHQ4EFgQU8a1KyM+pTCZ2yyA8
rem rC4P4m3qZAQwDQYJKoZIhvcNAQELBQADggGBABLpnUEPLR0+Zh/L+58pcZtaI16augOF32GQeOINkmQUceXLdSRwmczba4Qi
rem ly4nMPNBVtqBkLhLC4rFNe4bhGFvJ879YreL+sFr7ymqql7KOrdr7ULCZHg/frISGtqSnISZ8xcojsvD5tHmK8BApRKfKg6E
rem eYECmT5GDOjyNe/Co6ViigE2kuaUlbh25uFEExndY43lCtNH6Kx7IhK+KvkrFZvCf98qM7lPBvkrIJEd0ygcIwFVKVfEHWjq
rem tGia1eTjsZ8APKMk7Mnz3doNPhD74FnPvmsSIAPQzQb7FB8duqcdQvWyJohxqfLt62sqkc5V48xwResGspTL/ioMRzrCZWOL
rem 5jjUJya+iCuAvykbM4tCzzWfUx2sNbp47IVAiDtJY2gKzZE3Kty3BRZO91oxpEQBUmiLk2RNB+/xWuQB7lvZF0oPUEmIuve0
rem W/wM40frOtJB0UP8Gz68ZGyCGgXke5w7ZcWn2kq6CRb6mSkI8FgeS5mCyb+jP4/nrTb7qQ==
rem CERT.END
rem ===ADR-SIG-V1-END===
