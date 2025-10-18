import os
import uuid
import json
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import cv2
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import os, uuid, json, cv2, numpy as np, requests
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import os, uuid, json, cv2, numpy as np, requests
from osgeo import gdal, osr
import torch
import torchvision.models as models
import torchvision.transforms as T
from osgeo import gdal, osr

import numpy as np
import requests

app = FastAPI()

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories
BASE_DIR = os.path.dirname(__file__)
RAW_DIR = os.path.join(BASE_DIR, "../../data/raw")
DATA_DIR = os.path.join(BASE_DIR, "../../data/georeferenced")
SAT_DIR = os.path.join(BASE_DIR, "../../data/satellite_cache")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SAT_DIR, exist_ok=True)



# --- Preload CNN for embeddings ---
device = "cuda" if torch.cuda.is_available() else "cpu"
resnet_model = models.resnet18(pretrained=True)
resnet_model.eval()
resnet_model.to(device)

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor()
])


@app.get("/ping")
async def ping():
    return {"message": "Backend is alive 🚀"}


@app.post("/upload")
async def upload_image(file: UploadFile = File(...), bbox: str = Form(...)):
    # Save uploaded image
    file_ext = os.path.splitext(file.filename)[1]
    unique_name = f"{uuid.uuid4().hex}{file_ext}"
    file_path = os.path.join(RAW_DIR, unique_name)
    with open(file_path, "wb") as f:
        f.write(await file.read())

    bbox_coords = json.loads(bbox)
    return {
        "status": "success",
        "filename": file.filename,
        "stored_as": unique_name,
        "path": file_path,
        "bbox": bbox_coords
    }




RAW_DIR = "uploads/raw"
DATA_DIR = "uploads/georef"
SAT_DIR = "uploads/sat"

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SAT_DIR, exist_ok=True)

# --- Helper: fetch reference image ---
def fetch_reference_image(bbox, size=2048):
    lat_min, lon_min = bbox[0]
    lat_max, lon_max = bbox[1]
    esri_url = (
        f"https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"
        f"?bbox={lon_min},{lat_min},{lon_max},{lat_max}"
        f"&bboxSR=4326&size={size},{size}&format=png&f=image"
    )
    r = requests.get(esri_url, timeout=20)
    if r.status_code != 200:
        raise Exception("Failed to fetch reference image")
    ref_img_path = os.path.join(SAT_DIR, f"{uuid.uuid4()}_ref.png")
    with open(ref_img_path, "wb") as f:
        f.write(r.content)
    ref_img = cv2.imread(ref_img_path, cv2.IMREAD_COLOR)
    return ref_img, ref_img_path

# --- Helper: tile reference image ---
def tile_image(img, tile_size=512, stride=256):
    """Return tiles and their pixel coordinates in ref image"""
    tiles = []
    h, w = img.shape[:2]
    for y in range(0, h-tile_size+1, stride):
        for x in range(0, w-tile_size+1, stride):
            tiles.append(((x, y), img[y:y+tile_size, x:x+tile_size]))
    return tiles

# --- Helper: compute embeddings (placeholder, replace with AI model) ---
def compute_embedding(img):
    """
    Placeholder: convert to grayscale and flatten
    Replace with CNN embedding for real AI-based matching
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray.flatten() / 255.0

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor()
])

def compute_embedding(img):
    """
    Compute a fixed-length embedding using pretrained ResNet18.
    """
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = transform(img_rgb).unsqueeze(0).to(device)  # 1x3x224x224
    with torch.no_grad():
        feat = resnet_model(tensor)
        feat = feat.cpu().numpy().flatten()
        feat /= np.linalg.norm(feat) + 1e-8  # normalize
    return feat

def fetch_reference_image(bbox, size=2048):
    lat_min, lon_min = bbox[0]
    lat_max, lon_max = bbox[1]
    esri_url = (
        f"https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"
        f"?bbox={lon_min},{lat_min},{lon_max},{lat_max}"
        f"&bboxSR=4326&size={size},{size}&format=png&f=image"
    )
    r = requests.get(esri_url, timeout=20)
    if r.status_code != 200:
        raise Exception("Failed to fetch reference image")
    ref_img_path = os.path.join(SAT_DIR, f"{uuid.uuid4()}_ref.png")
    with open(ref_img_path, "wb") as f:
        f.write(r.content)
    ref_img = cv2.imread(ref_img_path, cv2.IMREAD_COLOR)
    return ref_img, ref_img_path

def tile_image(img, tile_size=512, stride=256):
    """Return tiles and their pixel coordinates in ref image"""
    tiles = []
    h, w = img.shape[:2]
    for y in range(0, h-tile_size+1, stride):
        for x in range(0, w-tile_size+1, stride):
            tiles.append(((x, y), img[y:y+tile_size, x:x+tile_size]))
    return tiles

@app.post("/georeference")
async def georeference_image(file: UploadFile = File(...), bbox: str = Form(...)):
    bbox = json.loads(bbox)  # [[lat_min, lon_min], [lat_max, lon_max]]
    file_ext = os.path.splitext(file.filename)[-1]
    file_id = str(uuid.uuid4())

    # save uploaded image ---
    raw_path = os.path.join(RAW_DIR, f"{file_id}{file_ext}")
    contents = await file.read()
    with open(raw_path, "wb") as f:
        f.write(contents)

    user_img = cv2.imread(raw_path, cv2.IMREAD_COLOR)
    if user_img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)
    h, w = user_img.shape[:2]

    # fetch reference image covering entire bbox ---
    try:
        ref_img, ref_path = fetch_reference_image(bbox, size=2048)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    ref_h, ref_w = ref_img.shape[:2]

    # compute embeddings ---
    user_emb = compute_embedding(user_img)

    # tile reference image ---
    tile_size = min(h, w, 512)
    stride = tile_size // 2
    tiles = tile_image(ref_img, tile_size=tile_size, stride=stride)

    best_score = -np.inf
    best_tile_coord = None

    # find best matching tile ---
    for (x, y), tile in tiles:
        tile_emb = compute_embedding(tile)
        sim = np.dot(user_emb, tile_emb)  # cosine similarity (embeddings normalized)
        if sim > best_score:
            best_score = sim
            best_tile_coord = (x, y, tile_size, tile_size)

    if best_tile_coord is None:
        return JSONResponse({"error": "Could not localize image in reference"}, status_code=500)

    x, y, tw, th = best_tile_coord

    # compute geographic coordinates of localized tile ---
    lon_min, lat_min = bbox[0][1], bbox[0][0]
    lon_max, lat_max = bbox[1][1], bbox[1][0]

    lon_res = (lon_max - lon_min) / ref_w
    lat_res = (lat_max - lat_min) / ref_h

    ul_lon = lon_min + x * lon_res
    ul_lat = lat_max - y * lat_res
    lr_lon = lon_min + (x + tw) * lon_res
    lr_lat = lat_max - (y + th) * lat_res

    # save georeferenced GeoTIFF ---
    georef_path = os.path.join(DATA_DIR, f"{file_id}_georef.tif")
    driver = gdal.GetDriverByName("GTiff")
    dst_ds = driver.Create(georef_path, w, h, 3, gdal.GDT_Byte)

    geotransform = (
        ul_lon,                          # top-left x
        (lr_lon - ul_lon)/w,             # pixel width
        0,
        ul_lat,                           # top-left y
        0,
        (lr_lat - ul_lat)/h               # pixel height
    )
    dst_ds.SetGeoTransform(geotransform)

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    dst_ds.SetProjection(srs.ExportToWkt())

    for i in range(3):
        dst_ds.GetRasterBand(i+1).WriteArray(user_img[:,:,i])
    dst_ds.FlushCache()
    dst_ds = None

    return {
        "status": "success",
        "original_file": file.filename,
        "stored_as": f"{file_id}_georef.tif",
        "georef_bbox": [[ul_lat, ul_lon], [lr_lat, lr_lon]],
        "match_score": float(best_score),
        "path": georef_path
    }



@app.get("/georeferenced/{filename}")
async def get_georef_image(filename: str):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return JSONResponse({"error": "File not found"}, status_code=404)
    return FileResponse(path, media_type="image/png")
