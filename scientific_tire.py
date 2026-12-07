"""Train a tire-tread classifier with optional TyreNet auxiliary supervision."""
import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from organize_inspection_data import visual_hash
from plate_detection import load_yolo, RUN as PLATE_RUN
from train import ROOT, TIRE_ARCHIVE, CLASSES, features
from scientific_retrain import interval, write_json

RUN = ROOT/"model/scientific_v2/tire"


def deep_features(net, images):
    import torch
    from torch.nn.functional import adaptive_avg_pool2d
    reps = []
    for start in range(0, len(images), 16):
        batch = np.stack(images[start:start+16])
        x = torch.from_numpy(batch).permute(0,3,1,2).float()/255
        layers = []
        with torch.inference_mode():
            for index, layer in enumerate(net.model[:11]):
                x = layer(x)
                if index in (4, 6, 10):
                    layers.append(adaptive_avg_pool2d(x,1).flatten(1))
        reps.extend(torch.cat(layers,1).numpy())
    return np.asarray(reps)


def encode(raw):
    with Image.open(BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return visual_hash(image), np.asarray(ImageOps.fit(image,(160,160)))


def binary_aux_label(path):
    for part in reversed(path.parent.parts):
        key = part.lower().replace("_", " ").strip()
        if key in ("defective", "defective tyre", "defective tyres", "bad", "defective images"):
            return 0
        if key in ("good", "good tyre", "good tyres", "good images", "non defective"):
            return 1
    return None


def normalized(data, reference):
    center = reference.mean(0)
    spread = reference.std(0)
    return (data-center)/np.maximum(spread, max(.00001,.05*spread.max()))/np.sqrt(data.shape[1])


def auxiliary_score(net, folder, target, exclude):
    candidates = {0:[], 1:[]}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in (".jpg",".jpeg",".png",".webp"):
            continue
        label = binary_aux_label(path.relative_to(folder))
        if label is not None:
            candidates[label].append(path)
    rng = random.Random(42)
    train, y = [], []
    for label, choices in candidates.items():
        rng.shuffle(choices)
        accepted = 0
        for path in choices:
            try:
                fingerprint, image = encode(path.read_bytes())
            except (OSError, ValueError):
                continue
            if any((fingerprint ^ seen).bit_count() <= 5 for seen in exclude):
                continue
            exclude.add(fingerprint)
            train.append(image)
            y.append(label)
            accepted += 1
            if accepted == 240:
                break
    if set(y) != {0,1}:
        raise ValueError("Expected labeled examples of both TyreNet categories")
    reference = deep_features(net, train)
    x = normalized(reference,reference)
    t = normalized(target,reference)
    labels = np.asarray(y)
    weights = len(labels)/(2*np.bincount(labels)[labels])
    coeff = np.linalg.solve(x.T@(x*weights[:,None])+.4*np.eye(x.shape[1]),
                            x.T@(weights*(2*labels-1)))
    print("Auxiliary images:", np.bincount(labels).tolist(),flush=True)
    return (t@coeff)[:,None], np.bincount(labels).tolist()


def matrix(scores, y, indices, threshold):
    actual = y[indices]
    predicted = scores >= threshold
    cm = np.bincount(actual*2+predicted,minlength=4).reshape(2,2)
    return cm


def metrics(cm):
    correct, total = int(cm.trace()), int(cm.sum())
    recalls = cm.diagonal()/cm.sum(1)
    return {"images":total,"accuracy":correct/total,
            "balanced_accuracy":float(np.mean(recalls)),"recall_per_class":recalls.tolist(),
            "accuracy_wilson_95":interval(correct,total),"confusion_matrix":cm.tolist()}


def distances(a,b):
    return np.maximum(0,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)


def fit(x,y,gamma,regularization):
    weights=len(y)/(2*np.bincount(y)[y])
    return np.linalg.solve(np.exp(-gamma*distances(x,x))+np.diag(regularization/weights),2*y-1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tyrenet",type=Path)
    args=parser.parse_args()
    split=json.loads((ROOT/"model/split.json").read_text())
    names=split["train"]+split["test"]
    y=np.asarray([CLASSES.index(name.split("/")[1]) for name in names])
    n=len(split["train"])
    train_set=set(split["train"])
    assert not train_set.intersection(split["test"])
    with ZipFile(TIRE_ARCHIVE) as archive:
        raw=[archive.read(name) for name in names]
    hashes,images=zip(*(encode(image) for image in raw))
    net=load_yolo()(PLATE_RUN/"yolo11n.pt").model.float().eval()
    import torch
    torch.set_num_threads(2)
    deep=deep_features(net,images)
    hog=np.asarray([features(image) for image in raw])
    aux, counts=auxiliary_score(net,args.tyrenet,deep,set(hashes))
    # Group visually similar training images before stratified validation assignment.
    groups=[]
    for index, digest in enumerate(hashes[:n]):
        matching=[group for group in groups if any((digest ^ hashes[j]).bit_count()<=5 for j in group)]
        collection=[index]
        for group in matching:
            collection.extend(group)
            groups.remove(group)
        groups.append(collection)
    rng=random.Random(42)
    rng.shuffle(groups)
    folds=[]
    for k in range(5):
        val=sorted(i for group in groups[k::5] for i in group)
        train=sorted(set(range(n))-set(val))
        if len(set(y[val])) != 2 or len(set(y[train])) != 2:
            raise ValueError("A fold lacks one tire class")
        folds.append((train,val))
    options={"hog":(hog,),"deep":(deep,),"hog_aux":(hog,aux),"combined":(hog,deep,aux)}
    best=None
    for kind, blocks in options.items():
        for gamma in (.2,.7,2.0):
            for reg in (.05,.25):
                scores=np.zeros(n)
                for train,val in folds:
                    x=np.column_stack([normalized(block,block[train]) for block in blocks])
                    scores[val]=np.exp(-gamma*distances(x[val],x[train]))@fit(x[train],y[train],gamma,reg)
                for threshold in (-.15,0,.1,.2):
                    val_result=metrics(matrix(scores,y,list(range(n)),threshold))
                    rank=(val_result["balanced_accuracy"],val_result["accuracy"],-abs(threshold))
                    if best is None or rank>best[0]:
                        best=(rank,kind,gamma,reg,threshold,val_result)
    _,kind,gamma,reg,threshold,val=best
    x=np.column_stack([normalized(block,block[:n]) for block in options[kind]])
    test=list(range(n,len(y)))
    coefficients=fit(x[:n],y[:n],gamma,reg)
    scores=np.exp(-gamma*distances(x[test],x[:n]))@coefficients
    result=metrics(matrix(scores,y,test,threshold))
    # Report the original holdout and a sensitivity analysis excluding near duplicates.
    independent=[i for i in test if not any((hashes[i]^h).bit_count()<=5 for h in hashes[:n])]
    subset=metrics(matrix(scores[np.asarray(independent)-n],y,independent,threshold)) if len(set(y[independent]))==2 else None
    report={"features":kind,"gamma":gamma,"ridge":reg,"threshold":threshold,
            "auxiliary_class_counts_defective_good":counts,"auxiliary_license":"CC BY 4.0",
            "source":"https://data.mendeley.com/datasets/32b5vfj6tc/1",
            "five_fold_validation":val,"test":result,"test_without_near_training_images":subset,
            "goal_met":result["balanced_accuracy"]>.80,
            "scope":"Tread archive classifications. TyreNet general defects used only for auxiliary features, no tread depth reference."}
    RUN.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(RUN/"classifier.npz", kind=kind, reference=x[:n],
                        feature_centers=np.concatenate([block[:n].mean(0) for block in options[kind]]),
                        feature_scales=np.concatenate([
                            np.maximum(block[:n].std(0), max(.00001,.05*block[:n].std(0).max()))
                            * np.sqrt(block.shape[1]) for block in options[kind]
                        ]),
                        coefficients=coefficients, gamma=gamma, threshold=threshold)
    write_json(RUN/"held_out_metrics.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()

