# ============================================
# Strava 2025 Running Route Animation Generator
# ============================================

# ============================================================
# How to Download Your Strava Data (Desktop Instructions)
# ============================================================
#
# 1. Go to https://www.strava.com and log in on a computer
#
# 2. Click your profile photo (top-right corner) → Settings
#
# 3. In the left sidebar, click "My Account"
#
# 4. Scroll down to the section called "Download or Delete Your Account"
#
# 5. Click "Get Started" under "Download Request"
#
# 6. Choose "Request Your Archive"
#    - This includes activities.csv and all GPS files (.fit, .fit.gz, .gpx)
#
# 7. Strava will email you a download link (usually within a few minutes,
#    but it can take longer for large accounts)
#
# 8. Download and unzip the archive
#
# 9. Set the EXPORT_DIR in line 55 to the unzipped archive
#
# Notes:
# - If GPS files are missing for some activities, those runs will be skipped
# - Very old activities may not include full GPS data
# - You only need to repeat this process if you want updated data
#
# ============================================================


import os
import gzip
import pandas as pd
import geopandas as gpd
import gpxpy
from fitparse import FitFile
from shapely.geometry import LineString, MultiLineString, GeometryCollection, box
import matplotlib.pyplot as plt
import numpy as np
import contextily as cx
from tqdm import tqdm
import imageio
import warnings
warnings.filterwarnings("ignore")

# ----------------------------
# 0. Settings - MODIFY THIS
# ----------------------------
EXPORT_DIR = "/path/to/your/strava/data"
os.chdir(EXPORT_DIR)
ACTIVITIES_DIR = "./activities" # this is standard with the strava download
VIDEO_PATH = "runs2025.mp4" # change with the name you'd like to save the file as
FPS = 10
VIDEO_DURATION = 20  # seconds
WIDTH, HEIGHT = 1920, 1080  # video resolution

# Run Bounding Box
MINX, MINY = -74.05, 40.66 # change with your boundary settings - you can google this
MAXX, MAXY = -73.90, 40.76 # change with your boundary settings - you can google this
bbox_geom = box(MINX, MINY, MAXX, MAXY)
bbox = gpd.GeoSeries([bbox_geom], crs="EPSG:4326")

# ----------------------------
# helper: parse durations
# ----------------------------
def parse_duration_from_row(row):
    for col in ["Moving Time", "Elapsed Time", "Moving_Time", "Elapsed_Time", "ElapsedTime", "MovingTime"]:
        if col in row.index and not pd.isna(row[col]):
            val = row[col]
            if isinstance(val, (int, float, np.integer, np.floating)):
                return float(val)
            if isinstance(val, str):
                s = val.strip()
                try:
                    return float(s)
                except:
                    pass
                parts = s.split(":")
                if len(parts) == 3:
                    try:
                        h, m, sec = [float(p) for p in parts]
                        return h*3600 + m*60 + sec
                    except:
                        pass
    return 0.0

# ----------------------------
# 1. Load CSV
# ----------------------------
activities = pd.read_csv("activities.csv") # this is auto generated - keep as is
activities["Activity Date"] = pd.to_datetime(activities["Activity Date"], errors="coerce")

runs_2025 = activities[
    (activities["Activity Type"] == "Run") &
    (activities["Activity Date"].dt.year == 2025)
].copy()
print(f"Found {len(runs_2025)} running activities in 2025.")

runs_2025["duration_seconds"] = runs_2025.apply(parse_duration_from_row, axis=1)
total_hours_year = runs_2025["duration_seconds"].fillna(0.0).sum() / 3600.0

# ----------------------------
# 2. Load GPS Geometries
# ----------------------------
geoms = []

def load_fit_gz(path):
    coords = []
    with gzip.open(path, "rb") as f:
        fit = FitFile(f.read())
    for record in fit.get_messages("record"):
        lat = record.get_value("position_lat")
        lon = record.get_value("position_long")
        if lat is not None and lon is not None:
            coords.append((lon * (180.0 / 2**31), lat * (180.0 / 2**31)))
    return coords

def load_gpx(path):
    coords = []
    with open(path, "r") as f:
        gpx = gpxpy.parse(f)
    for track in gpx.tracks:
        for segment in track.segments:
            coords.extend([(p.longitude, p.latitude) for p in segment.points])
    return coords

for _, row in runs_2025.iterrows():
    filename = row["Filename"]
    if not isinstance(filename, str) or filename.strip() == "":
        continue

    file_path = os.path.join(filename)
    if not os.path.exists(file_path):
        print(f"Missing file: {file_path}")
        continue

    try:
        if filename.lower().endswith(".fit.gz"):
            coords = load_fit_gz(file_path)
        elif filename.lower().endswith(".gpx"):
            coords = load_gpx(file_path)
        else:
            continue
    except Exception as e:
        print(f"Failed to parse {filename}: {e}")
        continue

    if len(coords) > 1:
        geoms.append({
            "id": row["Activity ID"],
            "date": row["Activity Date"],
            "geometry": LineString(coords),
            "duration_seconds": parse_duration_from_row(row),
        })

gdf = gpd.GeoDataFrame(geoms, geometry="geometry", crs="EPSG:4326")

# ----------------------------
# 3. Clip bounding box
# ----------------------------
def clip_geom(geom, bbox):
    clipped = gpd.GeoSeries([geom], crs="EPSG:4326").clip(bbox)
    if clipped.empty:
        return None
    result = clipped.iloc[0]
    if isinstance(result, (LineString, MultiLineString)):
        return result
    if isinstance(result, GeometryCollection):
        lines = [g for g in result.geoms if isinstance(g, LineString)]
        return lines[0] if len(lines)==1 else MultiLineString(lines) if len(lines)>1 else None
    return None

gdf["geometry"] = gdf.geometry.apply(lambda x: clip_geom(x, bbox))
gdf = gdf.dropna(subset=["geometry"]).explode(index_parts=False).reset_index(drop=True)

# ----------------------------
# 4. Overlap-based color
# ----------------------------
gdf = gdf.to_crs(epsg=3857)

def round_line(line, decimals=3):
    return LineString([(round(x, decimals), round(y, decimals)) for x,y in line.coords])

gdf["rounded"] = gdf.geometry.apply(round_line)
counts = gdf.groupby("rounded").size()
gdf["count"] = gdf["rounded"].map(counts)

from matplotlib import cm
max_count = gdf["count"].max() if len(gdf)>0 else 1
gdf["heat"] = gdf["count"] / max_count
gdf["final_color"] = gdf["heat"].apply(lambda x: cm.autumn(x))

# ----------------------------
# 5. Animation prep
# ----------------------------
gdf = gdf.sort_values("date").reset_index(drop=True)

all_dots = []
all_final_fade = []
run_ranges = []
current_idx = 0

ORANGE = (1.0, 0.4, 0.0, 1.0)
YELLOW = (1.0, 1.0, 0.0, 0.9)

# --- compute cumulative miles ---
# convert geometry length (meters in EPSG:3857) ⇒ miles
run_lengths = gdf.geometry.length / 1609.34
gdf["miles"] = run_lengths
total_miles_year = run_lengths.sum()

# Build flattened coordinate list
for i in range(len(gdf)):
    line = gdf.iloc[i].geometry
    xs, ys = line.xy
    coords = list(zip(xs, ys))

    start = current_idx
    for c in coords:
        all_dots.append(c)
        r, g_, b, _ = gdf.iloc[i]["final_color"]
        mixed = (0.6*r + 0.4*YELLOW[0],
                 0.6*g_ + 0.4*YELLOW[1],
                 0.6*b + 0.4*YELLOW[2],
                 0.6)
        all_final_fade.append(mixed)
        current_idx += 1
    end = current_idx - 1

    run_ranges.append((start, end, gdf.iloc[i]["date"], gdf.iloc[i]["miles"]))

all_dots = np.array(all_dots)

# compute bounding box for map
minx_pts, miny_pts = all_dots[:,0].min(), all_dots[:,1].min()
maxx_pts, maxy_pts = all_dots[:,0].max(), all_dots[:,1].max()
pad_x = (maxx_pts - minx_pts)*0.15
pad_y = (maxy_pts - miny_pts)*0.15
minx = minx_pts - pad_x
maxx = maxx_pts + pad_x
miny = miny_pts - pad_y
maxy = maxy_pts + pad_y

# render basemap
try:
    basemap_img, ext = cx.bounds2img(minx, miny, maxx, maxy, zoom=14,
                                     source=cx.providers.CartoDB.Positron)
    basemap_extent = (ext[0], ext[1], ext[2], ext[3])
except:
    basemap_img = None
    basemap_extent = (minx, maxx, miny, maxy)

# ----------------------------
# 6. Frames
# ----------------------------
total_frames = VIDEO_DURATION * FPS
frames = []

for frame_idx in tqdm(range(total_frames)):
    t_norm = frame_idx / max(1, total_frames-1)
    cutoff = int(t_norm * (len(all_dots)-1))

    dpi = 100
    fig, (ax_map, ax_stats) = plt.subplots(
        1,2, figsize=(WIDTH/dpi, HEIGHT/dpi),
        gridspec_kw={"width_ratios":[9,0.6], "wspace":0.005}
    )

    ax_map.set_axis_off()
    ax_map.set_xlim(minx, maxx)
    ax_map.set_ylim(miny, maxy)
    ax_map.set_aspect("equal")

    if basemap_img is not None:
        ax_map.imshow(basemap_img, extent=basemap_extent, origin="upper")

    # fade all past points
    if cutoff>0:
        past = all_dots[:cutoff]
        ax_map.scatter(past[:,0], past[:,1], s=6, c=all_final_fade[:cutoff], linewidths=0)

    # moving dot
    cur_x, cur_y = all_dots[cutoff]
    ax_map.scatter([cur_x],[cur_y], s=70, c=[ORANGE], edgecolors="k", linewidths=0.5)

    # determine month
    current_month = ""
    for i,(s,e,date,mi) in enumerate(run_ranges):
        if s <= cutoff <= e:
            current_month = date.strftime("%B")
            break
        if e < cutoff:
            current_month = date.strftime("%B")

    # month label (top center)
    ax_map.text((minx+maxx)/2, maxy - (maxy-miny)*0.03,
                current_month, fontsize=20, ha="center", weight="bold")

    # --- mileage counter bottom ---
    # find cumulative miles completed by cutoff
    cum_miles = 0.0
    for s,e,date,mi in run_ranges:
        if cutoff >= e:
            cum_miles += mi
        elif s <= cutoff <= e:
            frac = (cutoff - s) / max(1, (e - s))
            cum_miles += mi * frac
            break

    ax_map.text((minx+maxx)/2, miny + (maxy-miny)*0.03,
                f"{cum_miles:.1f} miles", fontsize=18,
                ha="center", weight="bold")

    # stats panel
    ax_stats.set_axis_off()
    ax_stats.set_facecolor("white")

    plt.subplots_adjust(left=0.01, right=0.99, top=0.985, bottom=0.01)

    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    frames.append(img)
    plt.close(fig)

# ----------------------------
# 7. Save video
# ----------------------------
imageio.mimsave(VIDEO_PATH, frames, fps=FPS, codec="libx264", ffmpeg_log_level="error")
print("Video saved:", VIDEO_PATH)
