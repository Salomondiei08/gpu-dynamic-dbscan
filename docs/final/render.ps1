param([string]$Deck = "$PSScriptRoot\Final_Presentation.pptx", [string]$Out = "$PSScriptRoot\png")
New-Item -ItemType Directory -Force $Out | Out-Null
Get-ChildItem $Out -Filter *.png | Remove-Item -Force
$pp = New-Object -ComObject PowerPoint.Application
$p = $pp.Presentations.Open($Deck, $true, $false, $false)
$i = 0
foreach ($s in $p.Slides) { $i++; $s.Export("$Out\s$('{0:D2}' -f $i).png", 'PNG', 1600, 900) }
$p.Close(); $pp.Quit()
"rendered $i slides"
