import requests
import json

url = "http://localhost:8000/api/predict-and-explain"
image_path = "images/00000001_000.png"

with open(image_path, "rb") as f:
    files = {"file": ("00000001_000.png", f, "image/png")}
    data = {"target_class": "Pneumonia", "opacity": "0.5"}
    response = requests.post(url, files=files, data=data)

if response.status_code == 200:
    res_json = response.json()
    print("==========================================")
    print("      FASTAPI PREDICT & EXPLAIN RESPONSE  ")
    print("==========================================")
    print("Model Version:", res_json["model_info"]["version"])
    print("Primary Finding:", res_json["primary_finding"]["class"], f"({res_json['primary_finding']['probability_percentage']})")
    print("Target Class Explained:", res_json["explanation"]["target_class"])
    print("Target Class Probability:", res_json["explanation"]["probability_percentage"])
    print("Heatmap URL base64 len:", len(res_json["explanation"]["heatmap_url"]))
    print("Overlay URL base64 len:", len(res_json["explanation"]["overlay_url"]))
    print("\nHuman Readable Explanation:\n", res_json["human_readable_explanation"])
    print("\nClinical Disclaimer:\n", res_json["disclaimer"])
    print("==========================================")
else:
    print("API Error:", response.status_code, response.text)
