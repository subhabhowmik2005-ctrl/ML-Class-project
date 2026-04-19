from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        data = {
            'gender': [request.form.get('gender')],
            'race_ethnicity': [request.form.get('race_ethnicity')],
            'parental_level_of_education': [request.form.get('parental_level_of_education')],
            'lunch': [request.form.get('lunch')],
            'test_preparation_course': [request.form.get('test_preparation_course')],
            'reading_score': [float(request.form.get('reading_score'))],
            'writing_score': [float(request.form.get('writing_score'))]
        }
        
        # Create DataFrame
        input_df = pd.DataFrame(data)
        
        # Make prediction
        prediction = model.predict(input_df)
        
        # Return result
        return render_template('index.html', prediction_text=f'Predicted Math Score: {prediction[0]:.2f}')
    
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)
