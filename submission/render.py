"""Reproduce the course video and its PDF slides on Windows with Python 3.12."""
import json
from pathlib import Path
import subprocess
import wave
from textwrap import wrap
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
import pandas as pd

tmp = Path("cache/render")
tmp.mkdir(exist_ok=True, parents=True)
out = Path("submission")
frames, script = [], []
white, accent, pale, bg = "#F5F6FA", "#59E1C2", "#B0BED1", "#0C1728"
rank = pd.read_csv("study/ranking.csv")
risk = pd.read_csv("study/dnf.csv")
detail = pd.read_csv("study/by_race.csv")
delta = detail.pivot(index=["year","round"], columns="model", values="Spearman")
delta = delta.XGBoost - delta.Grid


def put(x, y, text, size=34, color=white, font="segoeui", align="lt"):
    face = ImageFont.truetype("C:/Windows/Fonts/" + font + ".ttf", size)
    box = draw.textbbox((x,y), str(text), font=face, anchor=align)
    assert box[0] >= 0 and box[2] < 1600 and box[3] < 900, (text, box)
    draw.text((x,y), str(text), font=face, anchor=align, fill=color)


def start(section, title, speech):
    global draw
    frame = Image.new("RGB", (1600,900), bg)
    frames.append(frame)
    draw = ImageDraw.Draw(frame)
    script.append(speech)
    put(80,55,section.upper(),24,accent,"segoeuib")
    put(1520,55,f"F1CAST     /     {len(frames):02}",24,pale,"segoeuib","rt")
    put(78,130,title,56,white,"segoeuib")


def note(line):
    put(80,810,line,27,pale)


def textrows(items):
    for i,(name, body) in enumerate(items):
        y = 265 + 165*i
        put(80,y,name,36,accent,"segoeuib")
        for j,line in enumerate(wrap(body,62)):
            put(530,y+j*49,line,32)


def code(file, starts):
    lines = Path("study/"+file).read_text().splitlines()
    put(80,255,"study/"+file,32,accent,"consolab")
    y = 337
    for match, count in starts:
        n = next(i for i,s in enumerate(lines) if s.strip().startswith(match))
        for i in range(n,n+count):
            put(80,y,i+1,25,pale,"consola")
            put(162,y,lines[i].rstrip(),21,white,"consola")
            y += 42
        y += 27


def table(data, labels, columns, winners):
    for i,row in enumerate([labels]+data):
        y = 255 + 82*i
        for j,(x,s) in enumerate(zip(columns,row)):
            color = pale if i==0 else accent if (i,j) in winners else white
            put(x,y,s,29 if i==0 else 37,color,"segoeuib" if i==0 or color==accent else "segoeui",
                "rt" if j else "lt")
        draw.line((80,y+57,1520,y+57),fill="#354354",width=2)


start("CS 245   /   Machine Learning Lab", "F1CAST",
      "Can machine learning beat the starting grid at predicting a Formula One race? We tested two questions. Where will each driver finish? And how likely are they to retire before the end? We compared nine approaches on two complete seasons.")
put(78,246,"Predicting Formula 1 finishing order",68,white,"segoeuib")
put(78,335,"and retirement risk",68,accent,"segoeuib")
put(80,480,"2014–2025     /     252 races     /     5,067 driver results",36,pale)
put(80,650,"Muhammad Hassaan Nadeem",35,white,"segoeuib")
put(80,710,"Data collection, merging and features",30,pale)
put(855,650,"Muhammad Taha Anjum",35,white,"segoeuib")
put(855,710,"Model training and evaluation",30,pale)
note("Both team members share responsibility for the presentation and walkthrough.")

start("Dataset", "Three sources cover twelve seasons",
      "We used Ergast and Jolpica to build one record per driver per race, including Q one times, pit stops and standings. Fast F one adds circuit locations and completed laps from twenty eighteen onward. We joined Open Meteo weather by circuit and date. To avoid using race day conditions, we used weather from two days earlier.")
textrows([("Ergast and Jolpica","Race order, qualifying gaps, pit stops and standings extend coverage back to 2014."),
          ("FastF1","Circuit locations and lap counts match 3,458 results by season, round and driver code from 2018 through 2025."),
          ("Open-Meteo","ERA5 temperature, rain and wind at each circuit come from two UTC dates before the race.")])
note("Sources and attribution appear in study/SOURCES.md. Weather data © Open-Meteo, CC BY 4.0.")

start("Code walkthrough   /   1", "Each race uses only earlier results",
      "Here is the feature builder. The weather merge expects many drivers for one weather record. For each driver, shift moves the current result out of the rolling window. We average up to five earlier starts. We also aggregate teammates before shifting, so neither driver sees the other driver's result from the same race.")
code("build.py", [('df = df.merge(pd.read_csv',1), ('df[name] =',2), ('team = df.groupby',3)])
note("The feature list excludes current-race laps, stops, status and final position.")

start("Code walkthrough   /   2", "The last 48 races form a shared test set",
      "In evaluate dot py, the first ten seasons supply training data. The final two are held out. The encoder learns imputations and scaling on training rows, then transforms the test rows. The ranker receives the number of drivers in each race so it learns which drivers to compare. Results from earlier races update form, but model weights stay fixed.")
code("evaluate.py", [('train = df.query',2), ('x, xt = encode',1), ('sizes = train.groupby',4)])
note("Training covers 4,122 entries in 204 races. Testing covers 945 entries in 48 races.")

start("Finishing order   /   2024–2025", "XGBoost narrowly leads on overall order",
      "Each race gets equal weight. Higher Spearman correlation means the predicted order tracks the result more closely. X G Boost scores point seven one three, compared with point seven zero four for the grid. Mean absolute error stays close to three positions for both. The grid actually recovers more podium drivers, about seventy two percent.")
table([[m,f"{s:.3f}",f"{e:.3f}",f"{n:.4f}",f"{p:.1%}"] for m,s,e,n,p in rank.values],
      ["Approach","Spearman","MAE in places","NDCG","Podium overlap"],[80,665,966,1180,1520],
      {(4,1),(4,2),(4,3),(1,4)})
note("Lower MAE is better. Higher values are better for the other metrics. Teal marks the best result.")

start("Race-by-race comparison", "XGBoost beats the grid in 26 of 48 races",
      "The bars show each race separately. Above zero, X G Boost does better. Below zero, the grid does better. Almost all of the average gain came in twenty twenty four. The grid had a slight edge the next season, so the evidence for a consistent improvement is weak.")
put(80,248,"Difference in Spearman correlation between XGBoost and the grid",32,pale)
for x,label in [(152,"2024"),(858,"2025")]:
    put(x,345,label,33,white,"segoeuib")
for v in [-.2,0,.2]:
    y = 571-v*700
    put(122,y,f"{v:+.1f}",23,pale,"consola","rm")
    draw.line((150,y,1510,y),fill="#485971",width=2)
for i,v in enumerate(delta):
    x = 153+27*i+(57 if i>=24 else 0)
    draw.rectangle((x,min(571,571-v*700),x+18,max(571,571-v*700)),fill=accent if v>=0 else "#FF8A73")
note("Mean difference by season     +0.0206 in 2024      /      −0.0016 in 2025")

start("Retirement risk   /   2024–2025", "Retirements remain difficult to predict",
      "One hundred of the nine hundred and forty five test entries were retirements. We chose each decision threshold on twenty twenty two and twenty twenty three. X G Boost leads on all three metrics, but its precision recall area is only point one five one. The random forest comes very close on F one score.")
table([[m,f"{r:.3f}",f"{p:.3f}",f"{f:.4f}",f"{t:.2f}"] for m,r,p,f,t,_ in risk.values],
      ["Classifier","ROC-AUC","PR-AUC","F1 score","Threshold"],[80,660,955,1230,1520],{(3,1),(3,2),(3,3)})
put(80,702,"100 retirements in 945 starts give a positive rate of 10.6%.",33,white)
note("We exclude withdrawals, non-starts, illness, disqualifications and exclusions from the study.")

start("Conclusion", "The grid remains a strong benchmark",
      "For overall order, we would choose X G Boost, while keeping the grid for podium predictions. For risk, use X G Boost to rank drivers cautiously. At the selected threshold it found eighty eight retirements but raised six hundred and sixty one false alarms. The live email system remains separate. Its archived forecasts let us check future performance against real results.")
textrows([("Overall order","XGBoost has the lowest average error, but the gain over the grid is only 0.006 places."),
          ("Podium picks","The grid recovers 71.5% of podium finishers. XGBoost recovers 68.8%."),
          ("Retirement risk","XGBoost catches 88 of 100 retirements and flags 661 finishers. This limits its value as an alert.")])
note("The live email pipeline uses its own two-stage model. These results describe the historical experiment.")

for i,frame in enumerate(frames):
    frame.save(tmp/f"{i}.png")
frames[0].save(out/"F1CAST-slides.pdf", save_all=True, append_images=frames[1:], resolution=120, quality=95)
(out/"transcript.md").write_text("# F1CAST walkthrough\n\n"+"\n\n".join(f"**{i+1}**  {s}" for i,s in enumerate(script)),encoding="utf8")
(tmp/"script.json").write_text(json.dumps(script))
subprocess.run(["powershell.exe","-NoProfile","-File","submission/narrate.ps1"],check=True)
ff = imageio_ffmpeg.get_ffmpeg_exe()
items = []
duration = 0
for i in range(len(frames)):
    with wave.open(str(tmp/f"{i}.wav")) as wav:
        seconds = wav.getnframes()/wav.getframerate()+1
    duration += seconds
    subprocess.run([ff,"-y","-loglevel","error","-loop","1","-framerate","10","-i",str(tmp/f"{i}.png"),
                    "-i",str(tmp/f"{i}.wav"),"-af","apad","-t",str(seconds),"-c:v","libx264",
                    "-tune","stillimage","-threads","4","-preset","veryfast","-pix_fmt","yuv420p",
                    "-c:a","aac",str(tmp/f"{i}.mp4")],check=True)
    items.append(f"file '{i}.mp4'")
assert duration < 300
(tmp/"list.txt").write_text("\n".join(items))
subprocess.run([ff,"-y","-loglevel","error","-f","concat","-i",str(tmp/"list.txt"),"-c","copy",
                "-movflags","+faststart",str(out/"F1CAST-walkthrough.mp4")],check=True)
print("Seconds",duration)

