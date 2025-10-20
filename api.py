from flask import Flask, request, jsonify, render_template
from groq import Groq
from dotenv import load_dotenv
import os

# Load .env file (only API key)
load_dotenv()

app = Flask(__name__)

# Initialize Groq client using API key from .env
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

@app.route('/predict', methods=['POST'])
def predict_heart_disease():
    try:
        # Get JSON data from request
        data = request.get_json()
        
        # Extract all 13 inputs from the JSON data
        inputs = {
            'age': int(data['age']),
            'sex': int(data['sex']),
            'cp': int(data['cp']),
            'trestbps': int(data['trestbps']),
            'chol': int(data['chol']),
            'fbs': int(data['fbs']),
            'restecg': int(data['restecg']),
            'thalach': int(data['thalach']),
            'exang': int(data['exang']),
            'oldpeak': float(data['oldpeak']),
            'slope': int(data['slope']),
            'ca': int(data['ca']),
            'thal': int(data['thal'])
        }
        k = int(data['k'])
        
        # Prepare prompt for Groq model
        prompt = f"""
        You are a clinical AI assistant. Based on the following patient data, give:
        1. Probability of having heart disease (0–1 range)
        2. Top-{k} recommended drugs for treatment/prevention.

        Patient data: {inputs}

        Return output in JSON format only.
        """
        
        # Send request to Groq model
        completion = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}]
        )
        
        # Return AI response
        return jsonify({
            "status": "success",
            "prediction": completion.choices[0].message.content
        })
        
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/api', methods=['GET'])
def api_info():
    return jsonify({
        "message": "Heart Disease Prediction API",
        "endpoint": "/predict",
        "method": "POST",
        "required_fields": [
            "age", "sex", "cp", "trestbps", "chol", "fbs", 
            "restecg", "thalach", "exang", "oldpeak", 
            "slope", "ca", "thal", "k"
        ]
    })

if __name__ == '__main__':
    app.run(debug=True, port=5001)
