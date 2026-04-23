# this example uses requests
import requests
import json

params = {
  'models': 'deepfake',
  'api_user': '{192492570}',
  'api_secret': '{Q7p2YpApBoafb7L24PkDyRXC3DWGAuBt}'
}
files = {'media': open('/path/to/image.jpg', 'rb')}
r = requests.post('https://api.sightengine.com/1.0/check.json', files=files, data=params)

output = json.loads(r.text)

'''Response
The API will then return a JSON response with the deepfake score. This score is a float between 0 and 1. The higher the value, the higher the confidence that the image is a deepfake:

                
                
{
    "status": "success",
    "request": {
        "id": "req_0zrbHDeitGYY7wEGncAne",
        "timestamp": 1491402308.4762,
        "operations": 1
    },
    "type": {
      "deepfake": 0.01
    },
    "media": {
        "id": "med_0zrbk8nlp4vwI5WxIqQ4u",
        "uri": "https://sightengine.com/assets/img/examples/example-fac-1000.jpg"
    }
}'''