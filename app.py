from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from io import BytesIO
import base64

app = Flask(__name__)
CORS(app)

def fetch_usgs_wms(lat, lon, scale_km):
    """Fetches the base elevation image from USGS."""
    deg_span = scale_km / 30.32
    min_lon, max_lon = (lon % 360) - (deg_span / 2), (lon % 360) + (deg_span / 2)
    min_lat, max_lat = lat - (deg_span / 2), lat + (deg_span / 2)
    
    wms_url = "https://planetarymaps.usgs.gov/cgi-bin/mapserv"
    params = {
        "map": "/maps/earth/moon_simp_cyl.map",
        "service": "WMS",
        "request": "GetMap",
        "version": "1.1.1",
        "layers": "LOLA_steel",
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
    
    if b"ServiceExceptionReport" in response.content[:200]:
        raise Exception("USGS MapServer rejected the window configuration. Ensure coordinates are within -90/90.")
        
    return Image.open(BytesIO(response.content)).convert('L')

@app.route('/calculate-settlement', methods=['GET'])
def calculate_settlement():
    try:
        lat = float(request.args.get('lat', 0))
        lon = float(request.args.get('lon', 0))
        scale = float(request.args.get('scale', 100))
        weight_flat = float(request.args.get('w_flat', 0.5))
        weight_elev = float(request.args.get('w_elev', 0.5))
        
        # 1. Fetch Elevation Data Matrix (Original Image)
        img = fetch_usgs_wms(lat, lon, scale)
        elev_matrix = np.array(img, dtype=float)
        
        elev_norm = (elev_matrix - np.min(elev_matrix)) / (np.ptp(elev_matrix) + 0.001)
        
        # 2. Compute Terrain Slope Profile
        gy, gx = np.gradient(elev_matrix)
        slope_matrix = np.sqrt(gx**2 + gy**2)
        
        slope_norm = (slope_matrix - np.min(slope_matrix)) / (np.ptp(slope_matrix) + 0.001)
        flatness_matrix = 1.0 - slope_norm
        
        # 3. Process Multi-Criteria Suitability
        suitability_score = (flatness_matrix * weight_flat) + (elev_norm * weight_elev)
        suitability_score = (suitability_score - np.min(suitability_score)) / (np.ptp(suitability_score) + 0.001)
        
        # 4. Create Heatmap
        cmap = plt.get_cmap('RdYlGn')
        heatmap_img_array = cmap(suitability_score)
        heatmap_img = Image.fromarray((heatmap_img_array[:, :, :3] * 255).astype(np.uint8))
        
        # 5. Convert BOTH images to Base64 strings for JSON transfer
        heatmap_io = BytesIO()
        heatmap_img.save(heatmap_io, format='PNG')
        heatmap_b64 = base64.b64encode(heatmap_io.getvalue()).decode('utf-8')
        
        orig_io = BytesIO()
        img.save(orig_io, format='PNG')
        orig_b64 = base64.b64encode(orig_io.getvalue()).decode('utf-8')
        
        print("Processing complete. Sending dual-image payload.")
        
        # Return a JSON object containing both images ready to render in HTML
        return jsonify({
            "original": f"data:image/png;base64,{orig_b64}",
            "heatmap": f"data:image/png;base64,{heatmap_b64}"
        })

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)