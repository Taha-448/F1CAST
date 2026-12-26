$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.SelectVoice("Microsoft Zira Desktop")
$voice.Rate = 0
$lines = Get-Content cache/render/script.json -Raw | ConvertFrom-Json
for ($i = 0; $i -lt $lines.Count; $i++) {
    $voice.SetOutputToWaveFile((Join-Path (Get-Location) "cache/render/$i.wav"))
    $voice.Speak($lines[$i])
    $voice.SetOutputToNull()
}
$voice.Dispose()
