<#
.SYNOPSIS
    给 check-device.bat 追加内嵌数字签名块。

.DESCRIPTION
    签名块以 rem 注释形式写在文件末尾（exit /b 0 之后），不影响批处理运行。
    签名对象是「签名块之前的全部原始字节」，采用 SHA256 + RSA-PKCS1。
    证书以 DER->Base64 嵌入签名块，因此验证端不依赖本机证书存储。

    证书默认取本机 CN=HMUG12 / OpenClass-Box 的 3072 位自签名代码签名证书。

.PARAMETER File
    待签名的 .bat 路径。省略时自动取同目录下 *check-device.bat。

.PARAMETER Thumb
    签名证书指纹（SHA1）。

.PARAMETER Force
    文件已有签名块时允许覆盖。

.EXAMPLE
    .\check-device-sign.ps1
    .\check-device-sign.ps1 -File "D:\some\tool.bat" -Force
#>
param(
    [string]$File,
    [string]$Thumb = '3FB12933808E27C0ED52842C635683A517AEA2EF',
    [switch]$Force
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

if ($idx -ge 0) {
    if (-not $Force) { throw "文件已有签名块。要重新签名请加 -Force。" }
    $content = New-Object byte[] $idx
    [Array]::Copy($bytes, 0, $content, 0, $idx)
} else {
    $content = $bytes
}

$cert = Get-Item -LiteralPath "Cert:\CurrentUser\My\$Thumb" -ErrorAction Stop
$rsa = [Security.Cryptography.X509Certificates.RSACertificateExtensions]::GetRSAPrivateKey($cert)
if (-not $rsa) { throw "证书 $Thumb 没有可用的 RSA 私钥" }

$hashB64 = [Convert]::ToBase64String(
    [Security.Cryptography.SHA256]::Create().ComputeHash($content))
$sig = $rsa.SignData(
    $content,
    [Security.Cryptography.HashAlgorithmName]::SHA256,
    [Security.Cryptography.RSASignaturePadding]::Pkcs1)
$sigB64 = [Convert]::ToBase64String($sig)
$certB64 = [Convert]::ToBase64String(
    $cert.Export([Security.Cryptography.X509Certificates.X509ContentType]::Cert))

$lines = New-Object 'System.Collections.Generic.List[string]'
$lines.Add($BEGIN)
$lines.Add('rem ALG=SHA256-RSA-PKCS1')
$lines.Add("rem HASH=$hashB64")
$lines.Add("rem SIG=$sigB64")
$lines.Add('rem CERT.BEGIN')
for ($i = 0; $i -lt $certB64.Length; $i += 96) {
    $len = [Math]::Min(96, $certB64.Length - $i)
    $lines.Add('rem ' + $certB64.Substring($i, $len))
}
$lines.Add('rem CERT.END')
$lines.Add($END)

$blockBytes = $ascii.GetBytes(($lines.ToArray() -join "`r`n") + "`r`n")
$out = New-Object byte[] ($content.Length + $blockBytes.Length)
[Array]::Copy($content, 0, $out, 0, $content.Length)
[Array]::Copy($blockBytes, 0, $out, $content.Length, $blockBytes.Length)
[IO.File]::WriteAllBytes($File, $out)

Write-Output "已签名: $File"
Write-Output "证书主题: $($cert.Subject)"
Write-Output "证书指纹: $($cert.Thumbprint)"
Write-Output "签名对象: $($content.Length) 字节（签名块之前的全部原始字节）"
Write-Output "签名块大小: $($blockBytes.Length) 字节"
