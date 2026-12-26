<#
.SYNOPSIS
    校验 check-device.bat 的内嵌数字签名块。

.DESCRIPTION
    校验内容：
      1. 文件未被改动（签名块之前的字节哈希与块内 HASH 一致）
      2. RSA 签名有效（证书公钥可验签）
      3. 证书有效期状态
    证书从签名块内嵌的 DER 读取，验证端不依赖本机证书存储。

    注意：证书为自签名，签名用于校验文件完整性，不提供第三方信任链。

.EXAMPLE
    .\check-device-verify.ps1
    .\check-device-verify.ps1 -File "D:\some\tool.bat"
#>
param(
    [string]$File
)
$ErrorActionPreference = 'Stop'

$BEGIN = 'rem ===ADR-SIG-V1-BEGIN==='
$END   = 'rem ===ADR-SIG-V1-END==='

if (-not $File) {
    $hit = Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*check-device.bat' -File | Select-Object -First 1
    if (-not $hit) { throw "找不到 check-device.bat，请用 -File 指定路径" }
    $File = $hit.FullName
}
$File = (Resolve-Path -LiteralPath $File).Path

function Find-Seq([byte[]]$hay, [byte[]]$needle) {
    if ($needle.Length -gt $hay.Length) { return -1 }
    for ($i = 0; $i -le $hay.Length - $needle.Length; $i++) {
        $ok = $true
        for ($j = 0; $j -lt $needle.Length; $j++) {
            if ($hay[$i + $j] -ne $needle[$j]) { $ok = $false; break }
        }
        if ($ok) { return $i }
    }
    return -1
}

$ascii = [Text.Encoding]::ASCII
$bytes = [IO.File]::ReadAllBytes($File)
$idx = Find-Seq $bytes $ascii.GetBytes($BEGIN)
if ($idx -lt 0) {
    Write-Output "校验结果: 失败 —— 未找到签名块（文件未签名？）"
    exit 2
}

$content = New-Object byte[] $idx
[Array]::Copy($bytes, 0, $content, 0, $idx)
$blockText = $ascii.GetString($bytes, $idx, $bytes.Length - $idx)
$lines = $blockText -split "`r?`n"

$hashB64 = $null
$sigB64 = $null
$alg = $null
$certB64 = ''
$inCert = $false
$foundEnd = $false
foreach ($ln in $lines) {
    $ln = $ln.TrimEnd([char]13)
    if ($ln -eq $END) { $foundEnd = $true; break }
    if ($ln -eq 'rem CERT.BEGIN') { $inCert = $true; continue }
    if ($ln -eq 'rem CERT.END') { $inCert = $false; continue }
    if ($ln -like 'rem HASH=*') { $hashB64 = $ln.Substring(9) }
    elseif ($ln -like 'rem SIG=*') { $sigB64 = $ln.Substring(8) }
    elseif ($ln -like 'rem ALG=*') { $alg = $ln.Substring(8) }
    elseif ($inCert -and $ln -like 'rem *') { $certB64 += $ln.Substring(4) }
}

if (-not $hashB64 -or -not $sigB64 -or -not $certB64 -or -not $foundEnd) {
    Write-Output "校验结果: 失败 —— 签名块格式不完整或被破坏"
    exit 3
}

$calcB64 = [Convert]::ToBase64String(
    [Security.Cryptography.SHA256]::Create().ComputeHash($content))
if ($calcB64 -cne $hashB64) {
    Write-Output "校验结果: 失败 —— 文件内容与签名记录不一致（文件被改动）"
    Write-Output "  记录: $($hashB64.Substring(0,16))..."
    Write-Output "  实际: $($calcB64.Substring(0,16))..."
    exit 4
}

try {
    $certBytes = [Convert]::FromBase64String($certB64)
    $cert = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2 -ArgumentList (,$certBytes)
    $pub = [Security.Cryptography.X509Certificates.RSACertificateExtensions]::GetRSAPublicKey($cert)
    $sig = [Convert]::FromBase64String($sigB64)
    $ok = $pub.VerifyData(
        $content, $sig,
        [Security.Cryptography.HashAlgorithmName]::SHA256,
        [Security.Cryptography.RSASignaturePadding]::Pkcs1)
} catch {
    Write-Output "校验结果: 失败 —— 证书或签名解析出错: $($_.Exception.Message)"
    exit 5
}
if (-not $ok) {
    Write-Output "校验结果: 失败 —— RSA 签名验证不通过"
    exit 6
}

$now = Get-Date
$expired = ($now -lt $cert.NotBefore) -or ($now -gt $cert.NotAfter)

Write-Output "校验结果: 通过"
Write-Output "文件: $File"
Write-Output "签名对象: 签名块之前的全部字节（$($content.Length) 字节）"
Write-Output "算法: $alg"
Write-Output "证书主题: $($cert.Subject)"
Write-Output "证书指纹: $($cert.Thumbprint)"
Write-Output "有效期: $($cert.NotBefore) ~ $($cert.NotAfter)"
if ($expired) {
    Write-Output "警告: 证书当前不在有效期内"
} else {
    Write-Output "证书状态: 有效期内"
}
Write-Output "说明: 此证书为自签名证书，签名仅用于校验文件完整性，不提供第三方信任链。"
exit 0
