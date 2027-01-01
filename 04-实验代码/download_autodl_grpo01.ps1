# AutoDL autodl-01 / grpo-01 only. The path is encoded for Windows PowerShell 5.1.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$encoded = 'L3Jvb3QvRWFzeVJMLzA2LeWunumqjOS6p+eJqS/nrKwy56ugL2dycG8tMDEvMi42Leato+W8j+iuree7gy/mqKHlnovkuI7ml6Xlv5cv'
$path = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($encoded))
$dest = Join-Path $root $path.Substring('/root/EasyRL/'.Length)
$expected = [ordered]@{
    'README.md' = 1949
    'experiment_args.json' = 716
    'gradient_steps.jsonl' = 1729
    'grpo_config.json' = 5905
    'parameter_probe.json' = 249
    'reload_check.json' = 158
    'rollouts.jsonl' = 54535
    'run_metadata.json' = 1453
    'trainer_log.json' = 40780
}

$login = (Read-Host 'Paste current AutoDL SSH command (ssh -p PORT user@host)').Trim()
if ($login -notmatch '^ssh\s+-p\s+(\d+)\s+([\w.-]+@[\w.-]+)$') { throw 'Invalid SSH command' }
$port = $Matches[1]
$server = $Matches[2]
# Only ASCII crosses the SSH command line. Each file is one base64 line.
$command = 'cd $(echo ' + $encoded + ' | base64 -d) && for f in ' + ($expected.Keys -join ' ') + '; do base64 -w0 $f || exit 1; echo; done'
$lines = @(ssh -T -p $port $server $command)
if ($LASTEXITCODE -ne 0 -or $lines.Count -ne $expected.Count) { throw 'Check AutoDL instance, path and SSH output' }

$files = @{}
$i = 0
foreach ($name in $expected.Keys) {
    $bytes = [Convert]::FromBase64String($lines[$i++])
    if ($bytes.Length -ne $expected[$name]) { throw "Size mismatch: $name" }
    $file = Join-Path $dest $name
    if (Test-Path -LiteralPath $file) {
        if ([Convert]::ToBase64String([IO.File]::ReadAllBytes($file)) -cne $lines[$i-1]) { throw "Existing file differs: $file" }
    } else {
        $files[$name] = $bytes
    }
}
New-Item -ItemType Directory -Force -Path $dest | Out-Null
foreach ($name in $files.Keys) {
    $stream = [IO.File]::Open((Join-Path $dest $name), [IO.FileMode]::CreateNew)
    try { $stream.Write($files[$name], 0, $files[$name].Length) } finally { $stream.Dispose() }
}
Write-Host "AutoDL grpo-01 OK: 9/9 files, 107474 bytes. $dest"
