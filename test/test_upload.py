"""
Test uploading an image to check for errors
"""
import requests
from pathlib import Path

test_image = Path("c:\\Users\\Kirtan\\Desktop\\models - Copy\\BeIT-HPR_multi-model\\game\\real\\real_9967.jpg")

with open(test_image, 'rb') as f:
    files = {'image': f}
    response = requests.post('http://127.0.0.1:5000/upload', files=files)
    print(f"Status Code: {response.status_code}")
    print(f"Response Length: {len(response.text)}")
    print(f"Response:\n{response.text[:1000]}")
    
    if response.status_code != 200:
        print(f"\nERROR: {response.text}")
