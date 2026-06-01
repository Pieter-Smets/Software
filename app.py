from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import requests
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from io import BytesIO

app = Flask(__name__)
CORS(app) # Allows your HTML file to cross-communicate with Python

def fetch_usgs_wms(lat, lon, scale_km):
    """Fetches the base elevation image from USGS using the correct layer name."""
    deg_span = scale_km / 30.32
    min_lon, max_lon = (lon % 360) - (deg_span / 2), (lon % 360) + (deg_span / 2)
    min_lat, max_lat = lat - (deg_span / 2), lat + (deg_span / 2)
    
    wms_url = "https://planetarymaps.usgs.gov/cgi-bin/mapserv"
    params = {
        "map": "/maps/earth/moon_simp_cyl.map",
        "service": "WMS",
        "request": "GetMap",
        "version": "1.1.1",
        "layers": "LOLA_steel", # FIXED: Correct grayscale elevation layer name
        "styles": "",
        "srs": "EPSG:4326",
        "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
        "width": "600",
        "height": "600",
        "format": "image/png"
    }
    
    print(f"Fetching USGS tile for Lat: {lat}, Lon: {lon}...")
    response = requests.get(wms_url, params=params)
    
    if response.status_code != 200:
        raise Exception(f"USGS server returned HTTP status code {response.status_code}")
    
    # Catching internal WMS software rules exceptions
    if b"ServiceExceptionReport" in response.content[:200]:
        raise Exception("USGS MapServer rejected the window configuration. Ensure coordinates are within -90/90.")
        
    return Image.open(BytesIO(response.content)).convert('L') # Convert to Grayscale

@app.route('/calculate-settlement', methods=['GET'])
def calculate_settlement():
    try:
        lat = float(request.args.get('lat', 0))
        lon = float(request.args.get('lon', 0))
        scale = float(request.args.get('scale', 100))
        weight_flat = float(request.args.get('w_flat', 0.5))
        weight_elev = float(request.args.get('w_elev', 0.5))
        
        # 1. Fetch Elevation Data Matrix
        img = fetch_usgs_wms(lat, lon, scale)
        elev_matrix = np.array(img, dtype=float)
        
        # Normalize elevation profile data (0 to 1 scale)
        elev_norm = (elev_matrix - np.min(elev_matrix)) / (np.ptp(elev_matrix) + 0.001)
        
        # 2. Compute Terrain Slope Profile
        gy, gx = np.gradient(elev_matrix)
        slope_matrix = np.sqrt(gx**2 + gy**2)
        
        # Normalize and invert flatness data (1.0 = smooth flat terrain, 0.0 = steep drops)
        slope_norm = (slope_matrix - np.min(slope_matrix)) / (np.ptp(slope_matrix) + 0.001)
        flatness_matrix = 1.0 - slope_norm
        
        # 3. Process Multi-Criteria Suitability Optimization Mapping
        suitability_score = (flatness_matrix * weight_flat) + (elev_norm * weight_elev)
        suitability_score = (suitability_score - np.min(suitability_score)) / (np.ptp(suitability_score) + 0.001)
        
        # 4. Wrap matrix directly inside a standard Red-Yellow-Green Colormap
        cmap = plt.get_cmap('RdYlGn')
        heatmap_img = cmap(suitability_score)
        
        # Compile directly to standard image bytes array payload
        final_img = Image.fromarray((heatmap_img[:, :, :3] * 255).astype(np.uint8))
        img_io = BytesIO()
        final_img.save(img_io, 'PNG')
        img_io.seek(0)
        
        print("Heatmap generation complete. Streaming to client.")
        return send_file(img_io, mimetype='image/png')

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)