import requests

url = "http://localhost:30080/predict"
data = {
    "Pregnancies": 2,
    "Glucose": 148,
    "BloodPressure": 72,
    "SkinThickness": 35,
    "Insulin": 0,
    "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.627,
    "Age": 50
}

try:
    print("Sending POST request to the API...")
    response = requests.post(url, json=data)
    response.raise_for_status()  # Check for HTTP errors

    print("Status Code:", response.status_code)
    print("Response:")
    print(response.json())

except requests.exceptions.RequestException as e:
    print(f"Error connecting to the API: {e}")