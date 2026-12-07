import csv, io, re, subprocess, json, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--extra-train", type=int, default=0)
parser.add_argument("--fresh-test", type=int, default=0)
options = parser.parse_args()
if options.fresh_test and (options.extra_train or not 1 <= options.fresh_test <= 200):
    parser.error("--fresh-test requires 1 to 200 frames per test folder and no extra training frames")
if options.extra_train < 0 or options.extra_train > 900:
    parser.error("--extra-train must be between 0 and 900")

base=Path("data/brake_lights")
base.mkdir(parents=True, exist_ok=True)
def fetch(url):
    return subprocess.run(["curl.exe","-fsSL","--retry","1","--max-time","35",url],check=True,capture_output=True).stdout
meta=json.loads(fetch("https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/GXFRCQ"))
groups={}
for item in meta["data"]["latestVersion"]["files"]:
    group=item.get("directoryLabel","")
    file=item["dataFile"]
    match=re.fullmatch(r"frame_(\d+)\.png",file["filename"])
    if match and re.fullmatch(r"(Day|Night|Rainy|Cloudy)_(On|Off)(_[12])?",group):
        groups.setdefault(group,[]).append((int(match[1]),file["id"]))
def job(task):
    group, frame, key, split=task
    state=group.split("_")[1].lower()
    dest=base / "images" / split / state / f"{group}_{frame:05}.jpg"
    if not dest.is_file():
        raw=fetch(f"https://dataverse.harvard.edu/api/access/datafile/{key}")
        with Image.open(io.BytesIO(raw)) as img:
            photo=ImageOps.exif_transpose(img).convert("RGB")
            photo.thumbnail((480,480),Image.Resampling.LANCZOS)
            temporary = dest.with_suffix(".tmp")
            photo.save(temporary, format="JPEG", quality=95)
            temporary.replace(dest)
    with Image.open(dest) as img:
        img.load()
        size=img.size
        digest=hashlib.sha256(img.tobytes()).hexdigest()
    return dict(split=split,state=state,recording=group,dataverse_id=key,frame=frame,image=dest.relative_to(base).as_posix(),width=size[0],height=size[1],pixel_sha256=digest)
def try_job(task):
    for attempt in range(3):
        try:
            return job(task)
        except (OSError, SyntaxError, ValueError, subprocess.CalledProcessError) as exc:
            if attempt == 2:
                print(f"Skipping unreadable source {task[0]} frame {task[1]}: {exc}", flush=True)
    return None

jobs=[]
for group, frames in sorted(groups.items()):
    split=("test" if group.endswith("_2") else "val" if group.startswith("Cloudy") else "train")
    state=group.split("_")[1].lower()
    (base/"images"/split/state).mkdir(parents=True,exist_ok=True)
    frames=sorted(frames)
    chosen = [frames[(i*len(frames)+len(frames)//2)//60] for i in range(60)]
    if split == "train" and options.extra_train:
        already_selected = set(chosen)
        remaining = [pair for pair in frames if pair not in already_selected]
        chosen += [remaining[(i*len(remaining)+len(remaining)//2)//options.extra_train]
                   for i in range(options.extra_train)]
    if options.fresh_test:
        if split != "test":
            continue
        excluded = set(chosen)
        remaining = [pair for pair in frames if pair not in excluded]
        chosen = [remaining[(i*len(remaining)+len(remaining)//2)//options.fresh_test]
                  for i in range(options.fresh_test)]
    for frame, key in chosen:
        jobs.append((group, frame, key, split))
assert len(groups)==12
with ThreadPoolExecutor(max_workers=16) as pool:
    rows=[]
    for row in pool.map(try_job,jobs):
        if row is None:
            continue
        rows.append(row)
        if len(rows)%60==0:
            print(len(rows),row["recording"],flush=True)
seen={}
clean=[]
for row in sorted(rows,key=lambda row: ("test","val","train").index(row["split"])):
    key=row["pixel_sha256"]
    if key in seen and seen[key]["state"]!=row["state"]:
        raise ValueError("Duplicate with conflicting annotation")
    if key not in seen:
        clean.append(row)
        seen[key]=row
manifest_name = "manifest_expanded.csv" if options.extra_train else "manifest.csv"
if options.fresh_test:
    manifest_name = "manifest_fresh_test.csv"
manifest = base / manifest_name
with manifest.with_suffix(".tmp").open("w",newline="",encoding="utf8") as file:
    writer=csv.DictWriter(file,fieldnames=list(clean[0]))
    writer.writeheader()
    writer.writerows(clean)
manifest.with_suffix(".tmp").replace(manifest)
print(len(clean),flush=True)

